# -*- coding: utf-8 -*-
"""WBIA plugin: Hybrid MiewID + LightGlue re-identification.

Two-stage pipeline:
  1. MiewID retrieves top-k candidates (fast global embedding)
  2. LightGlue re-ranks shortlist (precise local feature matching)
  3. Scores fused via weighted sigmoid combination
"""
from __future__ import absolute_import, division, print_function

import numpy as np
import tqdm
import utool as ut
import vtool as vt
import wbia
from wbia import dtool as dt
from wbia.constants import ANNOTATION_TABLE
from wbia.control import controller_inject

from wbia_hybrid.core import (
    DEFAULT_CONFIG,  # noqa: F401
    _load_config,
    fuse_scores,
)

(print, rrr, profile) = ut.inject2(__name__)

_, register_ibs_method = controller_inject.make_ibs_register_decorator(__name__)

register_api = controller_inject.get_wbia_flask_api(__name__)
register_route = controller_inject.get_wbia_flask_route(__name__)

register_preproc_annot = controller_inject.register_preprocs['annot']


# ---------------------------------------------------------------------------
# Two-stage matching
# ---------------------------------------------------------------------------

def _distance_to_score(distance):
    """Convert MiewID cosine distance [0, 2] to similarity score [0, 1]."""
    return (2.0 - distance) / 2.0


@register_ibs_method
def hybrid_match_scores(ibs, qaid, daid_list, config_path=None, shortlist_k=None):
    """Two-stage MiewID retrieval + LightGlue re-ranking.

    Args:
        ibs: WBIA controller.
        qaid: Query annotation ID.
        daid_list: List of database annotation IDs to match against.
        config_path: Path to hybrid config JSON (optional).
        shortlist_k: Number of MiewID top-k candidates for LightGlue
            re-ranking. Overrides config file value if provided.

    Returns:
        list[float]: Fused scores, one per daid in daid_list.
    """
    config = _load_config(config_path)
    shortlist_k = shortlist_k if shortlist_k is not None else config['shortlist_k']
    alpha = config['alpha']
    sigmoid_k = config['sigmoid_k']
    sigmoid_x0 = config['sigmoid_x0']
    lg_config_path = config.get('lightglue_config_path')

    daid_list = list(daid_list)

    # Stage 1: MiewID scores all candidates (fast, ~30ms total)
    miewid_distances = ibs.miew_id_predict_light_distance(qaid, daid_list)
    miewid_scores = np.array([_distance_to_score(d) for d in miewid_distances])

    # Select top-k for LightGlue re-ranking
    k = min(shortlist_k, len(daid_list))
    top_k_indices = np.argsort(-miewid_scores)[:k]
    top_k_set = set(top_k_indices)
    shortlist_daids = [daid_list[i] for i in top_k_indices]

    # Stage 2: LightGlue re-ranks shortlist (~17ms per pair)
    lg_scores_raw = ibs.lightglue_match_scores(
        qaid, shortlist_daids, config_path=lg_config_path
    )

    # Build final score array
    final_scores = np.zeros(len(daid_list), dtype=np.float64)

    # Fused scores for shortlisted candidates
    for rank, idx in enumerate(top_k_indices):
        final_scores[idx] = fuse_scores(
            miewid_scores[idx], lg_scores_raw[rank],
            alpha, sigmoid_k, sigmoid_x0,
        )

    # Non-shortlisted candidates keep MiewID-only score (scaled by alpha)
    for i in range(len(daid_list)):
        if i not in top_k_set:
            final_scores[i] = alpha * miewid_scores[i]

    return final_scores.tolist()


# ---------------------------------------------------------------------------
# Depc table: Hybrid (pairwise similarity)
# ---------------------------------------------------------------------------

class HybridConfig(dt.Config):  # NOQA
    def get_param_info_list(self):
        return [
            ut.ParamInfo('config_path', None),
            ut.ParamInfo('shortlist_k', 50),
        ]


def get_match_results(depc, qaid_list, daid_list, score_list, config):
    """Convert table results into AnnotMatch objects.

    Uses np.sum for name-level aggregation (HotSpotter nsum-style).
    """
    unique_qaids, groupxs = ut.group_indices(qaid_list)
    grouped_daids = ut.apply_grouping(daid_list, groupxs)
    grouped_scores = ut.apply_grouping(score_list, groupxs)

    ibs = depc.controller
    unique_qnids = ibs.get_annot_nids(unique_qaids)

    _iter = zip(unique_qaids, unique_qnids, grouped_daids, grouped_scores)
    for qaid, qnid, daids, scores in _iter:
        dnids = ibs.get_annot_nids(daids)

        annot_scores = np.array(scores)
        daid_list_ = np.array(daids)
        dnid_list_ = np.array(dnids)

        # Remove self-match
        is_valid = daid_list_ != qaid
        daid_list_ = daid_list_.compress(is_valid)
        dnid_list_ = dnid_list_.compress(is_valid)
        annot_scores = annot_scores.compress(is_valid)

        match_result = wbia.AnnotMatch()
        match_result.qaid = qaid
        match_result.qnid = qnid
        match_result.daid_list = daid_list_
        match_result.dnid_list = dnid_list_
        match_result._update_daid_index()
        match_result._update_unique_nid_index()

        grouped_annot_scores = vt.apply_grouping(
            annot_scores, match_result.name_groupxs
        )
        # nsum: sum of annotation scores per name (HotSpotter-style)
        name_scores = np.array([np.sum(s) for s in grouped_annot_scores])
        match_result.set_cannonical_name_score(annot_scores, name_scores)
        yield match_result


class HybridRequest(dt.base.VsOneSimilarityRequest):
    _symmetric = True
    _tablename = 'Hybrid'

    @ut.accepts_scalar_input
    def get_fmatch_overlayed_chip(request, aid_list, overlay=True, config=None):
        depc = request.depc
        ibs = depc.controller
        chips = ibs.get_annot_chips(aid_list)
        return chips

    def render_single_result(request, cm, aid, **kwargs):
        depc = request.depc
        ibs = depc.controller
        chips = request.get_fmatch_overlayed_chip([cm.qaid, aid])
        return vt.stack_image_list(chips)

    def postprocess_execute(request, table, parent_rowids, rowids, result_list):
        qaid_list, daid_list = list(zip(*parent_rowids))
        score_list = ut.take_column(result_list, 0)
        depc = request.depc
        config = request.config
        cm_list = list(
            get_match_results(depc, qaid_list, daid_list, score_list, config)
        )
        table.delete_rows(rowids)
        return cm_list

    def execute(request, *args, **kwargs):
        result_list = super(HybridRequest, request).execute(*args, **kwargs)
        qaids = kwargs.pop('qaids', None)
        if qaids is not None:
            result_list = [
                result for result in result_list if result.qaid in qaids
            ]
        return result_list


@register_preproc_annot(
    tablename='Hybrid',
    parents=[ANNOTATION_TABLE, ANNOTATION_TABLE],
    colnames=['score'],
    coltypes=[float],
    configclass=HybridConfig,
    requestclass=HybridRequest,
    fname='hybrid',
    rm_extern_on_delete=True,
    chunksize=None,
)
def wbia_plugin_hybrid(depc, qaid_list, daid_list, config):
    ibs = depc.controller

    qaids = list(set(qaid_list))
    daids = list(set(daid_list))

    shortlist_k = config.get('shortlist_k', 50)

    qaid_score_dict = {}
    for qaid in tqdm.tqdm(qaids, desc='Hybrid matching'):
        scores = ibs.hybrid_match_scores(
            qaid,
            daids,
            config_path=config['config_path'],
            shortlist_k=shortlist_k,
        )
        qaid_score_dict[qaid] = dict(zip(daids, scores))

    for qaid, daid in zip(qaid_list, daid_list):
        if qaid == daid:
            daid_score = 0.0
        else:
            aid_score_dict = qaid_score_dict.get(qaid, {})
            daid_score = aid_score_dict.get(daid, 0.0)
        yield (daid_score,)


if __name__ == '__main__':
    r"""
    CommandLine:
        python -m wbia_hybrid._plugin --allexamples
    """
    import multiprocessing

    multiprocessing.freeze_support()
    ut.doctest_funcs()
