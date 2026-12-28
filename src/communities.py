from __future__ import annotations

import networkx as nx
import pandas as pd


def find_communities(graph: nx.DiGraph, account_scores: pd.DataFrame, min_size: int = 3) -> list[dict]:
    if graph.number_of_nodes() == 0:
        return []

    undirected = graph.to_undirected()
    groups = nx.community.louvain_communities(undirected, seed=7, weight=None)
    score_map = dict(zip(account_scores["account"], account_scores["risk_score"]))
    level_map = dict(zip(account_scores["account"], account_scores["risk_level"]))

    communities = []
    for index, members in enumerate(groups, start=1):
        accounts = sorted(members)
        if len(accounts) < min_size:
            continue
        scores = [int(score_map.get(acc, 0)) for acc in accounts]
        high = [acc for acc in accounts if int(score_map.get(acc, 0)) >= 70]
        communities.append(
            {
                "community_id": index,
                "size": len(accounts),
                "accounts": accounts,
                "high_risk_accounts": high,
                "high_risk_count": len(high),
                "max_score": max(scores) if scores else 0,
                "avg_score": round(sum(scores) / len(scores), 1) if scores else 0,
                "top_level": level_map.get(max(accounts, key=lambda acc: score_map.get(acc, 0)), "низкий"),
            }
        )

    communities.sort(key=lambda item: (-item["high_risk_count"], -item["max_score"], -item["size"]))
    for index, item in enumerate(communities, start=1):
        item["community_id"] = index
    return communities


def community_of(communities: list[dict], account: str) -> dict | None:
    for item in communities:
        if account in item["accounts"]:
            return item
    return None
