"""Interaction + profile search methods for SQLite storage.

Extracted verbatim from ``_profiles.py`` (the Search bucket). Profile CRUD lives
in ``profiles._profile_store``; interaction CRUD in ``profiles._interaction_store``.
The shared ``_build_tags_sql`` helper stays module-level in ``_profiles`` (it is
used by both this bucket and ProfileStore) and is imported here.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from reflexio.models.api_schema.retriever_schema import (
    SearchInteractionRequest,
    SearchUserProfileRequest,
)
from reflexio.models.api_schema.service_schemas import (
    Interaction,
    Status,
    UserProfile,
)
from reflexio.models.config_schema import SearchMode
from reflexio.server import search_runtime
from reflexio.server.services.embedding_text import resolve_retrieval_threshold
from reflexio.server.services.offline_tuner.profile.records import (
    PROVISIONAL_PROFILE_FEATURE,
    provisional_profile_marker,
)

from .._base import (
    SQLiteStorageBase,
    _build_status_sql,
    _effective_search_mode,
    _epoch_now,
    _json_loads,
    _rank_unicode_lexical_rows,
    _row_to_interaction,
    _row_to_profile,
    _sanitize_fts_query,
    _true_rrf_merge,
    _unicode_lexical_candidate_limit,
    _unicode_lexical_fts_query,
    _uses_unicode_lexical_fallback,
    _vector_rank_rows,
)
from .._profile_tuning import ServableProfileTuning
from .._profiles import _build_tags_sql

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ProfileSearch:
    """One profile search's resolved request, mode and canonical filters."""

    req: SearchUserProfileRequest
    mode: SearchMode
    query_embedding: list[float] | None
    threshold: float
    match_count: int
    conditions: list[str]
    params: list[object]


class ProfileSearchMixin:
    """Mixin providing profile + interaction search."""

    # Type hints for instance attributes/methods provided by SQLiteStorageBase via MRO
    _fetchall: Any
    _lock: Any
    _servable_profile_tunings: Any
    embedding_model_name: str
    #: The offline-tuner switch, installed by the configurator that built this
    #: storage. None (no configurator switch) never serves a provisional profile.
    profile_tuning_enabled: Callable[[], bool] | None = None

    # ------------------------------------------------------------------
    # Search — Interactions & Profiles
    # ------------------------------------------------------------------

    @SQLiteStorageBase.handle_exceptions
    def search_interaction(
        self,
        search_interaction_request: SearchInteractionRequest,
        query_embedding: list[float] | None = None,
    ) -> list[Interaction]:
        req = search_interaction_request
        has_query = bool(req.query)
        match_count = req.most_recent_k or 10
        mode = _effective_search_mode(req.search_mode, query_embedding, req.query)
        threshold = resolve_retrieval_threshold(
            req.threshold,
            model_name=self.embedding_model_name,
        )

        conditions: list[str] = ["i.user_id = ?"]
        params: list[str | int | float] = [req.user_id]

        if req.request_id:
            conditions.append("i.request_id = ?")
            params.append(req.request_id)
        if req.start_time:
            conditions.append("i.created_at >= ?")
            params.append(req.start_time.timestamp())
        if req.end_time:
            conditions.append("i.created_at <= ?")
            params.append(req.end_time.timestamp())

        where_clause = " AND ".join(conditions)
        overfetch = match_count * 5 if mode != SearchMode.FTS else match_count

        # Vector-only: rank by embedding similarity
        if (
            mode in (SearchMode.VECTOR, SearchMode.HYBRID)
            and query_embedding
            and not has_query
        ):
            vector_limit = match_count * 10
            sql = f"""SELECT i.* FROM interactions i
                      WHERE {where_clause}
                      ORDER BY i.created_at DESC
                      LIMIT ?"""
            rows = self._fetchall(sql, (*params, vector_limit))
            rows = _vector_rank_rows(
                rows,
                query_embedding,
                match_count,
                threshold=threshold,
            )
        elif has_query:
            # FTS search (with optional HYBRID re-ranking)
            query = req.query or ""
            fts_query = _sanitize_fts_query(query)
            fts_conditions = ["interactions_fts MATCH ?", *conditions]
            fts_where = " AND ".join(fts_conditions)
            fts_params: list[str | int | float] = [fts_query, *params, overfetch]
            sql = f"""SELECT i.* FROM interactions i
                      JOIN interactions_fts f ON i.interaction_id = f.rowid
                      WHERE {fts_where}
                      ORDER BY bm25(interactions_fts, 1.0, 2.0)
                      LIMIT ?"""
            fts_rows = self._fetchall(sql, tuple(fts_params))
            if _uses_unicode_lexical_fallback(query):
                unicode_sql = f"""SELECT i.* FROM interactions_unicode_fts uf
                              JOIN interactions i ON i.rowid = uf.rowid
                              WHERE interactions_unicode_fts MATCH ?
                              AND {where_clause}
                              ORDER BY bm25(interactions_unicode_fts)
                              LIMIT ?"""
                unicode_candidates = self._fetchall(
                    unicode_sql,
                    (
                        _unicode_lexical_fts_query(query),
                        *params,
                        _unicode_lexical_candidate_limit(overfetch),
                    ),
                )
                unicode_rows = _rank_unicode_lexical_rows(
                    unicode_candidates,
                    query,
                    ("content", "user_action_description"),
                    overfetch,
                )
                fts_rows = _true_rrf_merge(
                    fts_rows,
                    unicode_rows,
                    "interaction_id",
                    overfetch,
                )

            if mode == SearchMode.HYBRID and query_embedding:
                vec_limit = match_count * 10
                vec_sql = f"""SELECT i.* FROM interactions i
                              WHERE {where_clause}
                              ORDER BY i.created_at DESC
                              LIMIT ?"""
                vec_candidates = self._fetchall(vec_sql, (*params, vec_limit))
                vec_rows = _vector_rank_rows(
                    vec_candidates,
                    query_embedding,
                    overfetch,
                    threshold=threshold,
                )
                rows = _true_rrf_merge(
                    fts_rows,
                    vec_rows,
                    "interaction_id",
                    match_count,
                )
            else:
                rows = fts_rows[:match_count]
        else:
            if req.most_recent_k:
                # No query — just fetch most recent interactions by time
                sql = f"""SELECT i.* FROM interactions i
                          WHERE {where_clause}
                          ORDER BY i.created_at DESC
                          LIMIT ?"""
                rows = self._fetchall(sql, (*params, req.most_recent_k))
                return [_row_to_interaction(r) for r in reversed(rows)]
            return []

        interactions = [_row_to_interaction(r) for r in rows]
        if req.most_recent_k:
            sorted_ints = sorted(interactions, key=lambda x: x.created_at, reverse=True)
            return list(reversed(sorted_ints[: req.most_recent_k]))
        return interactions

    @SQLiteStorageBase.handle_exceptions
    def search_user_profile(
        self,
        search_user_profile_request: SearchUserProfileRequest,
        status_filter: list[Status | None] | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[UserProfile]:
        if status_filter is None:
            status_filter = [None]

        req = search_user_profile_request
        match_count = req.top_k or 10
        current_ts = _epoch_now()
        has_query = bool(req.query)
        mode = _effective_search_mode(req.search_mode, query_embedding, req.query)
        threshold = resolve_retrieval_threshold(
            req.threshold,
            model_name=self.embedding_model_name,
        )
        has_embedding = query_embedding is not None
        logger.info(
            "Profile search: requested_mode=%s, effective_mode=%s, has_query=%s, has_embedding=%s, user_id=%s",
            req.search_mode,
            mode,
            has_query,
            has_embedding,
            req.user_id,
        )

        conditions: list[str] = ["p.expiration_timestamp >= ?"]
        params: list[object] = [current_ts]

        if req.user_id:
            conditions.append("p.user_id = ?")
            params.append(req.user_id)
        if req.start_time:
            conditions.append("p.last_modified_timestamp >= ?")
            params.append(int(req.start_time.timestamp()))
        if req.end_time:
            conditions.append("p.last_modified_timestamp <= ?")
            params.append(int(req.end_time.timestamp()))
        if req.source:
            conditions.append("p.source = ?")
            params.append(req.source)
        if status_filter is not None:
            frag, sparams = _build_status_sql(status_filter, col="p.status")
            conditions.append(frag)
            params.extend(sparams)
        tag_frag, tag_params = _build_tags_sql("p", req.tags)
        if tag_frag:
            conditions.append(tag_frag)
            params.extend(tag_params)

        search = _ProfileSearch(
            req=req,
            mode=mode,
            query_embedding=query_embedding,
            threshold=threshold,
            match_count=match_count,
            conditions=conditions,
            params=params,
        )
        if not self._provisional_profile_overlays(req, current_ts):
            rows = self._ranked_profile_rows(search, {})
        else:
            # Re-read the overlay under the connection lock and keep it until
            # every candidate is read, so a rejection, profile change or
            # erasure commits wholly before or wholly after this search.
            with self._lock:
                overlays = self._provisional_profile_overlays(req, current_ts)
                rows = self._ranked_profile_rows(search, overlays)

        profiles = [_row_to_profile(r) for r in rows]
        logger.info("Profile search: %d profiles before post-filtering", len(profiles))

        # Apply filters that can't easily go into SQL
        filtered: list[UserProfile] = []
        for profile in profiles:
            if req.custom_feature and (
                req.custom_feature.lower() not in str(profile.custom_features).lower()
            ):
                continue
            filtered.append(profile)
            if len(filtered) >= match_count:
                break
        return filtered

    def _provisional_profile_overlays(
        self, req: SearchUserProfileRequest, now: int
    ) -> dict[str, ServableProfileTuning]:
        """Pending tuner corrections this search serves, keyed by profile ID.

        Only customer retrieval for one explicit user serves a provisional
        correction: a search inside an HTTP search request, while the
        offline-tuner switch is on. Internal reads (extraction, consolidation)
        and provenance lookups by ``generated_from_request_id`` see canonical
        profiles only. A switched-off or unreadable switch hides every
        unconfirmed correction without deleting it.
        """
        enabled = self.profile_tuning_enabled
        if not req.user_id or req.generated_from_request_id or enabled is None:
            return {}
        scope = search_runtime.current()
        while scope is not None and not scope.http_owned:
            scope = scope.parent_scope
        if scope is None:
            return {}
        try:
            switched_on = enabled()
        except Exception:  # noqa: BLE001 - an unknown switch serves canonical only
            logger.warning(
                "Offline tuner switch unavailable; serving canonical profiles only",
                exc_info=True,
            )
            return {}
        if not switched_on:
            return {}
        return self._servable_profile_tunings(req.user_id, now=now)

    def _ranked_profile_rows(  # noqa: C901
        self,
        search: _ProfileSearch,
        overlays: dict[str, ServableProfileTuning],
    ) -> list[Any]:
        """Rank candidate rows, serving each overlay in place of its predecessor.

        An overlaid profile is ranked on its corrected content and embedding
        only: its predecessor's text is excluded from the lexical legs and its
        vector is replaced before cosine ranking. The pending content index is
        a separate FTS table, so its lexical hits are fused with the profile
        hits by rank (RRF), the same way the Unicode fallback leg is.
        """
        req = search.req
        mode = search.mode
        query_embedding = search.query_embedding
        threshold = search.threshold
        match_count = search.match_count
        conditions = list(search.conditions)
        params = list(search.params)
        where_clause = " AND ".join(conditions)
        overfetch = match_count * 5 if mode != SearchMode.FTS else match_count

        def overlay(rows: list[Any]) -> list[Any]:
            return [_serve_overlay(row, overlays) for row in rows]

        # The predecessor's own text must not match while its correction is served.
        lexical_where = where_clause
        lexical_params: list[object] = list(params)
        if overlays:
            lexical_where += (
                f" AND p.profile_id NOT IN ({','.join('?' for _ in overlays)})"
            )
            lexical_params.extend(overlays)
        pending_ids = [item.proposal_id for item in overlays.values()]
        pending_where = (
            f"a.status = 'pending' AND a.operation_id IN "
            f"({','.join('?' for _ in pending_ids)}) AND {where_clause}"
        )

        # Pure vector search: fetch all candidates, rank by cosine similarity
        if mode == SearchMode.VECTOR and query_embedding:
            if req.generated_from_request_id:
                conditions.append("p.generated_from_request_id = ?")
                params.append(req.generated_from_request_id)
                where_clause = " AND ".join(conditions)
            sql = f"""SELECT p.* FROM profiles p
                      WHERE {where_clause}
                      ORDER BY p.last_modified_timestamp DESC"""
            rows = overlay(self._fetchall(sql, tuple(params)))
            logger.info(
                "VECTOR search: %d candidates fetched, ranking by embedding", len(rows)
            )
            rows = _vector_rank_rows(
                rows,
                query_embedding,
                match_count,
                threshold=threshold,
            )
        elif req.query:
            query = req.query
            fts_query = _sanitize_fts_query(query)
            sql = f"""SELECT p.* FROM profiles p
                      JOIN profiles_fts f ON p.profile_id = f.profile_id
                      WHERE profiles_fts MATCH ?
                      AND {lexical_where}
                      ORDER BY bm25(profiles_fts, 0.0, 1.0)
                      LIMIT ?"""
            params_list: list[object] = [fts_query, *lexical_params, overfetch]
            fts_rows = self._fetchall(sql, tuple(params_list))
            if overlays:
                pending_sql = f"""SELECT p.* FROM profile_tuning_pending_fts f
                              JOIN profile_tuning_attempts a ON a.attempt_id = f.rowid
                              JOIN profiles p ON p.profile_id = a.profile_id
                              AND p.user_id = a.user_id
                              WHERE profile_tuning_pending_fts MATCH ?
                              AND {pending_where}
                              ORDER BY bm25(profile_tuning_pending_fts)
                              LIMIT ?"""
                pending_rows = self._fetchall(
                    pending_sql, (fts_query, *pending_ids, *params, overfetch)
                )
                fts_rows = _true_rrf_merge(
                    fts_rows, overlay(pending_rows), "profile_id", overfetch
                )
            if _uses_unicode_lexical_fallback(query):
                unicode_sql = f"""SELECT p.* FROM profiles_unicode_fts uf
                              JOIN profiles p ON p.rowid = uf.rowid
                              WHERE profiles_unicode_fts MATCH ?
                              AND {lexical_where}
                              ORDER BY bm25(profiles_unicode_fts)
                              LIMIT ?"""
                unicode_limit = _unicode_lexical_candidate_limit(overfetch)
                unicode_query = _unicode_lexical_fts_query(query)
                unicode_candidates = list(
                    self._fetchall(
                        unicode_sql, (unicode_query, *lexical_params, unicode_limit)
                    )
                )
                if overlays:
                    pending_unicode_sql = f"""SELECT p.* FROM profile_tuning_pending_unicode_fts uf
                              JOIN profile_tuning_attempts a ON a.attempt_id = uf.rowid
                              JOIN profiles p ON p.profile_id = a.profile_id
                              AND p.user_id = a.user_id
                              WHERE profile_tuning_pending_unicode_fts MATCH ?
                              AND {pending_where}
                              ORDER BY bm25(profile_tuning_pending_unicode_fts)
                              LIMIT ?"""
                    unicode_candidates += overlay(
                        self._fetchall(
                            pending_unicode_sql,
                            (unicode_query, *pending_ids, *params, unicode_limit),
                        )
                    )
                unicode_rows = _rank_unicode_lexical_rows(
                    unicode_candidates,
                    query,
                    ("content", "expanded_terms"),
                    overfetch,
                )
                fts_rows = _true_rrf_merge(
                    fts_rows,
                    unicode_rows,
                    "profile_id",
                    overfetch,
                )
            logger.info("FTS search: %d results from BM25", len(fts_rows))

            if mode == SearchMode.HYBRID and query_embedding:
                logger.info("HYBRID merging FTS + vector results via RRF")
                vec_limit = match_count * 10
                vec_sql = f"""SELECT p.* FROM profiles p
                              WHERE {where_clause}
                              ORDER BY p.last_modified_timestamp DESC
                              LIMIT ?"""
                vec_candidates = overlay(self._fetchall(vec_sql, (*params, vec_limit)))
                vec_rows = _vector_rank_rows(
                    vec_candidates,
                    query_embedding,
                    overfetch,
                    threshold=threshold,
                )
                rows = _true_rrf_merge(
                    fts_rows,
                    vec_rows,
                    "profile_id",
                    match_count,
                )
            else:
                rows = fts_rows
        elif query_embedding:
            # HYBRID without query text: rank by embedding only
            if req.generated_from_request_id:
                conditions.append("p.generated_from_request_id = ?")
                params.append(req.generated_from_request_id)
                where_clause = " AND ".join(conditions)
            sql = f"""SELECT p.* FROM profiles p
                      WHERE {where_clause}
                      ORDER BY p.last_modified_timestamp DESC"""
            rows = overlay(self._fetchall(sql, tuple(params)))
            logger.info(
                "HYBRID (no query text) search: %d candidates, ranking by embedding",
                len(rows),
            )
            rows = _vector_rank_rows(
                rows,
                query_embedding,
                match_count,
                threshold=threshold,
            )
        else:
            if req.generated_from_request_id:
                conditions.append("p.generated_from_request_id = ?")
                params.append(req.generated_from_request_id)
                where_clause = " AND ".join(conditions)
            sql = f"""SELECT p.* FROM profiles p
                      WHERE {where_clause}
                      ORDER BY p.last_modified_timestamp DESC
                      LIMIT ?"""
            params_list = [*params, overfetch]
            rows = self._fetchall(sql, tuple(params_list))
        return overlay(rows)


def _serve_overlay(row: Any, overlays: dict[str, ServableProfileTuning]) -> Any:
    """Return ``row``, or its pending correction served in its place.

    The correction keeps the predecessor's identity, filters, lifecycle and
    access state, and replaces the content, embedding and lineage root. The
    predecessor's span and expansion describe the old text, so they are not
    served. ``custom_features`` gains the provisional marker. Idempotent.
    """
    served = overlays.get(row["profile_id"])
    if served is None:
        return row
    values = dict(row)
    features = _json_loads(values.get("custom_features"))
    values.update(
        content=served.content,
        embedding=served.embedding,
        generated_from_request_id=served.root_request_id,
        source_span=None,
        expanded_terms=None,
        custom_features=json.dumps(
            {
                **(features if isinstance(features, dict) else {}),
                PROVISIONAL_PROFILE_FEATURE: provisional_profile_marker(
                    served.proposal_id
                ),
            }
        ),
    )
    return values
