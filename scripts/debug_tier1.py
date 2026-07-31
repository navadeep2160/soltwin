"""
Debug script for Tier 1 scoring bug.
"""
import torch
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("debug")

# Load dataset
dataset = torch.load("/mnt/d/soltwin-data/processed/training_dataset.pt", map_location="cpu", weights_only=False)
tier2 = dataset.get("tier2", {})
graphs = tier2.get("graphs", [])
labels = tier2.get("labels", [])

logger.info("=== LABEL DEBUG ===")
logger.info("Total graphs: %d", len(graphs))
logger.info("Total labels: %d", len(labels))
logger.info("First 10 labels: %s", labels[:10])
logger.info("Label types: %s", set(type(l).__name__ for l in labels[:20]))

# Count by label type
from collections import Counter
c = Counter(labels)
logger.info("Label distribution: %s", dict(c))

# Check string vs int comparison
logger.info("\n=== COMPARISON TEST ===")
logger.info('labels[0] == \"NORMAL\": %s', labels[0] == "NORMAL")
logger.info('labels[0] != \"NORMAL\": %s', labels[0] != "NORMAL")
if isinstance(labels[0], int):
    logger.info("Labels are INTEGERS. Bug confirmed: l == \"NORMAL\" is always False.")
elif isinstance(labels[0], str):
    logger.info("Labels are STRINGS.")

# Load checkpoint and score a few graphs individually
logger.info("\n=== SCORING DEBUG ===")
ckpt = torch.load("/mnt/d/soltwin-data/processed/tier1_signet.pt", map_location="cpu", weights_only=False)
logger.info("Checkpoint keys: %s", list(ckpt.keys()))
logger.info("Centroid shape: %s", ckpt["centroid"].shape if "centroid" in ckpt else "MISSING")
logger.info("Std: %.4f", ckpt.get("std", -1))

# Manual scoring of first 5 healthy and first 5 attack graphs
from src.models.tier1_signet import GINEncoder, Tier1SimSiam

device = torch.device("cpu")
config = ckpt["config"]
model = Tier1SimSiam(
    in_channels=config["in_channels"],
    hidden_channels=config["hidden_channels"],
    num_layers=config["num_layers"],
    proj_dim=config["proj_dim"],
)
model.encoder.load_state_dict(ckpt["encoder_state_dict"])
model.projection.load_state_dict(ckpt["projection_state_dict"])
model = model.to(device)
model.eval()

centroid = ckpt["centroid"].to(device)
std = ckpt["std"]
mean_dist = ckpt.get("mean_dist", None)

logger.info("\n=== MANUAL SCORING ===")
logger.info("Std from checkpoint: %.4f", std)

# Score first 5 graphs
for i in range(min(5, len(graphs))):
    g = graphs[i].to(device)
    batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=device)
    with torch.no_grad():
        z = model(g.x, g.edge_index, batch_vec)  # encoder output

    distance = torch.norm(z - centroid).item()
    score_old = torch.sigmoid(torch.tensor(distance / std)).item()

    if mean_dist is not None:
        score_new = torch.sigmoid(torch.tensor((distance - mean_dist) / std)).item()
        logger.info("Graph %d: label=%s, distance=%.2f, old_score=%.4f, new_score=%.4f", 
                    i, labels[i], distance, score_old, score_new)
    else:
        logger.info("Graph %d: label=%s, distance=%.2f, old_score=%.4f", 
                    i, labels[i], distance, score_old)

logger.info("\n=== VERDICT ===")
if isinstance(labels[0], int):
    logger.info("BUG 1: Labels are integers. evaluate_tier1 checks l == \"NORMAL\" → never matches.")
    logger.info("FIX: Change to l == 0 (or l == \"NORMAL\" if you convert labels).")
else:
    logger.info("Labels are strings. No label bug.")

logger.info("BUG 2: Scoring uses sigmoid(distance/std) without subtracting mean.")
logger.info("FIX: Use sigmoid((distance - mean_dist) / std) per Deep SVDD.")