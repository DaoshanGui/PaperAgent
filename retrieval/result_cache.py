"""Small in-process cache for pinned web retrieval only. No answer or conversation caching."""

import json
from copy import deepcopy
from functools import lru_cache

from retrieval.hybrid_search import HybridSearcher


def _stamp(cfg):
    files = (
        cfg.manifest_path,
        cfg.chunks_path,
        cfg.dense_ids_path,
        cfg.dense_index_path,
        cfg.sparse_index_path,
        cfg.papers_meta_path,
    )
    return tuple(
        (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if (s := p.stat() if p.exists() else None)
        else None
        for p in files
    )


@lru_cache(maxsize=96)
def _lookup(config, scope, stamp, query, top_k, mode, filters, sparse_query):
    return HybridSearcher(config, paper_ids=scope).search(
        query, top_k, mode=mode, filters=json.loads(filters), sparse_query=sparse_query
    )


class CachedSearcher(HybridSearcher):
    @classmethod
    def for_backend(cls, backend):
        # Only the built-in disk reader is determined by config, file stamps and scope.
        # A custom backend may depend on external state and must keep its own lifetime.
        return cls if backend is HybridSearcher else backend

    def search(self, query, top_k=None, *, mode="hybrid_rerank", filters=None, sparse_query=None):
        if top_k is not None and (type(top_k) is not int or not 0 < top_k <= 40):
            return super().search(
                query, top_k, mode=mode, filters=filters, sparse_query=sparse_query
            )
        key = json.dumps(filters, sort_keys=True, ensure_ascii=False)
        result = _lookup(
            self.config, self.paper_ids, _stamp(self.config), query, top_k, mode, key, sparse_query
        )
        return deepcopy(result)

    def reset(self):
        _lookup.cache_clear()
        super().reset()
