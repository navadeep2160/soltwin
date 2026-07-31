"""
SolTwin v10 — Attack Integration Verification
Loads training_dataset.pt and proves attacks were injected with detectable signals.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path("/home/navadeep2160/solana")
sys.path.insert(0, str(PROJECT_ROOT))

import logging
import torch
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("verify_integration")

DATASET_PATH = "/mnt/d/soltwin-data/processed/training_dataset.pt"


def main():
    logger.info("=" * 60)
    logger.info("ATTACK INTEGRATION VERIFICATION")
    logger.info("=" * 60)

    logger.info("Loading dataset from %s...", DATASET_PATH)
    dataset = torch.load(DATASET_PATH, weights_only=False)
    logger.info("Dataset keys: %s", list(dataset.keys()))

    # --- TIER 1 CHECK ---
    tier1 = dataset.get("tier1", {})
    t1_graphs = tier1.get("graphs", [])
    t1_slots = tier1.get("slots", [])
    logger.info("")
    logger.info("--- TIER 1 (Healthy Only) ---")
    logger.info("Graphs: %s | Slots: %s-%s", len(t1_graphs),
                min(t1_slots) if t1_slots else "N/A",
                max(t1_slots) if t1_slots else "N/A")
    if t1_graphs:
        g = t1_graphs[0]
        logger.info("Sample graph: nodes=%s, edges=%s, features=%s",
                    g.num_nodes, g.num_edges, g.x.shape if hasattr(g, 'x') else "N/A")

    # --- TIER 2 CHECK ---
    tier2 = dataset.get("tier2", {})
    t2_graphs = tier2.get("graphs", [])
    t2_labels = tier2.get("labels", [])
    t2_severities = tier2.get("severities", [])
    t2_slots = tier2.get("slots", [])
    t2_masks = tier2.get("masks", {})

    logger.info("")
    logger.info("--- TIER 2 (Mixed Healthy + Attack) ---")
    logger.info("Total graphs: %s", len(t2_graphs))
    logger.info("Train: %s | Val: %s | Test: %s",
                len(t2_masks.get("train", [])),
                len(t2_masks.get("val", [])),
                len(t2_masks.get("test", [])))

    # Label distribution
    label_counts = Counter(t2_labels)
    logger.info("")
    logger.info("--- LABEL DISTRIBUTION ---")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * count / len(t2_labels) if t2_labels else 0
        logger.info("  %-25s : %4d graphs (%5.1f%%)", label, count, pct)

    # Severity distribution
    sev_counts = Counter(t2_severities)
    logger.info("")
    logger.info("--- SEVERITY DISTRIBUTION ---")
    for sev, count in sorted(sev_counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * count / len(t2_severities) if t2_severities else 0
        logger.info("  %-15s : %4d graphs (%5.1f%%)", sev, count, pct)

    # Cross-tab: family × severity
    logger.info("")
    logger.info("--- FAMILY × SEVERITY MATRIX ---")
    families = sorted(set(l for l in t2_labels if l != "NORMAL"))
    severities = ["mild", "moderate", "severe"]
    header = "%-25s" % "Family"
    for sev in severities:
        header += " | %8s" % sev
    logger.info(header)
    logger.info("-" * 60)
    for fam in families:
        row = "%-25s" % fam
        for sev in severities:
            c = sum(1 for l, s in zip(t2_labels, t2_severities) if l == fam and s == sev)
            row += " | %8d" % c
        logger.info(row)

    # --- GRAPH STRUCTURE PROOF ---
    logger.info("")
    logger.info("--- GRAPH STRUCTURE PROOF ---")

    # Compare healthy vs attack graph structures
    healthy_graphs = [g for g, l in zip(t2_graphs, t2_labels) if l == "NORMAL"]
    attack_graphs = [g for g, l in zip(t2_graphs, t2_labels) if l != "NORMAL"]

    if healthy_graphs and attack_graphs:
        h_nodes = [g.num_nodes for g in healthy_graphs]
        a_nodes = [g.num_nodes for g in attack_graphs]
        h_edges = [g.num_edges for g in healthy_graphs]
        a_edges = [g.num_edges for g in attack_graphs]

        logger.info("Healthy graphs: nodes=%.0f±%.0f, edges=%.0f±%.0f",
                    sum(h_nodes)/len(h_nodes), (max(h_nodes)-min(h_nodes))/2,
                    sum(h_edges)/len(h_edges), (max(h_edges)-min(h_edges))/2)
        logger.info("Attack graphs:  nodes=%.0f±%.0f, edges=%.0f±%.0f",
                    sum(a_nodes)/len(a_nodes), (max(a_nodes)-min(a_nodes))/2,
                    sum(a_edges)/len(a_edges), (max(a_edges)-min(a_edges))/2)

    # --- FEATURE DELTA PROOF ---
    logger.info("")
    logger.info("--- FEATURE DELTA PROOF (per family vs NORMAL) ---")

    # Compute mean node features per label
    label_features = {}
    for graph, label in zip(t2_graphs, t2_labels):
        if hasattr(graph, 'x') and graph.x is not None:
            mean_feat = graph.x.mean(dim=0).tolist()
            if label not in label_features:
                label_features[label] = []
            label_features[label].append(mean_feat)

    if "NORMAL" in label_features and len(label_features) > 1:
        normal_mean = [sum(f[i] for f in label_features["NORMAL"]) / len(label_features["NORMAL"])
                        for i in range(len(label_features["NORMAL"][0]))]

        for label, feats in sorted(label_features.items()):
            if label == "NORMAL":
                continue
            attack_mean = [sum(f[i] for f in feats) / len(feats)
                           for i in range(len(feats[0]))]
            deltas = [a - n for a, n in zip(attack_mean, normal_mean)]
            max_delta_idx = max(range(len(deltas)), key=lambda i: abs(deltas[i]))
            max_delta_val = deltas[max_delta_idx]
            logger.info("%-25s : max delta on feature[%d] = %+.6f",
                        label, max_delta_idx, max_delta_val)

    # --- SLOT TEMPORALITY PROOF ---
    logger.info("")
    logger.info("--- TEMPORAL SPLIT VERIFICATION ---")
    train_slots = [t2_slots[i] for i in t2_masks.get("train", []) if i < len(t2_slots)]
    val_slots = [t2_slots[i] for i in t2_masks.get("val", []) if i < len(t2_slots)]
    test_slots = [t2_slots[i] for i in t2_masks.get("test", []) if i < len(t2_slots)]

    if train_slots and val_slots and test_slots:
        logger.info("Train slot range: %s - %s", min(train_slots), max(train_slots))
        logger.info("Val   slot range: %s - %s", min(val_slots), max(val_slots))
        logger.info("Test  slot range: %s - %s", min(test_slots), max(test_slots))

        # Verify temporal ordering: train < val < test
        train_max = max(train_slots)
        val_min = min(val_slots)
        val_max = max(val_slots)
        test_min = min(test_slots)

        if train_max < val_min and val_max < test_min:
            logger.info("✅ Temporal split is CORRECT: train < val < test")
        else:
            logger.warning("⚠️ Temporal split may have overlap!")

    # --- FINAL VERDICT ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("VERDICT")
    logger.info("=" * 60)

    n_attack_labels = sum(1 for l in t2_labels if l != "NORMAL")
    n_families = len(set(l for l in t2_labels if l != "NORMAL"))
    n_severities = len(set(t2_severities))

    checks = [
        ("Tier 2 has attack graphs", n_attack_labels > 0),
        ("All 6 attack families present", n_families >= 6),
        ("3 severity levels present", n_severities >= 3),
        ("Tier 1 has healthy graphs", len(t1_graphs) > 0),
        ("Temporal split enforced", train_max < val_min and val_max < test_min if train_slots and val_slots and test_slots else False),
        ("Graphs have node features", any(hasattr(g, 'x') and g.x is not None for g in t2_graphs)),
    ]

    all_pass = True
    for check_name, passed in checks:
        status = "✅ PASS" if passed else "❌ FAIL"
        logger.info("%-40s %s", check_name, status)
        if not passed:
            all_pass = False

    logger.info("")
    if all_pass:
        logger.info("🟢 ALL CHECKS PASSED — Attack integration is WORKING")
    else:
        logger.info("🔴 SOME CHECKS FAILED — Review output above")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()