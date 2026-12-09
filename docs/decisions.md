# Responsible AI decision records

## DR-001 — retain the saved production cancellation pipeline

**Context:** The saved logistic pipeline has the documented held-out comparison against the neural challenger. **Decision:** Retain the saved pipeline and threshold artifact at 0.10; do not retrain or silently retune. **Consequence:** Results remain reproducible, while operational actions require separate validation.

## DR-002 — use assistance bands, not automatic denial

**Context:** A probability threshold is a prioritization signal, not proof of customer intent. **Decision:** Use no action below 0.10, proactive confirmation from 0.10 to below 0.20, and human support review at 0.20+. **Consequence:** Higher-risk orders receive review and false positives can consume support capacity; no band automatically cancels an order.

## DR-003 — treat city fairness results as diagnostic

**Context:** City is observed in the test data, but city groups are not protected demographic groups and positive counts are small. **Decision:** Report selection/TPR/FPR/precision by city and flag ratios below 0.80 without claiming demographic fairness. **Consequence:** The analysis identifies monitoring priorities while avoiding an unsupported protected-class conclusion.

## Risk register

| Risk | Impact | Control |
|---|---|---|
| Rare labels and unstable city metrics | Misleading comparisons | Show counts; repeat on larger, appropriate samples |
| Proxy/geographic disparity | Unequal outreach | Review city diagnostics and investigate operational causes |
| False positives | Customer friction/support cost | Confirmation and human review, never automatic denial |
| Distribution shift | Degraded predictions | Monitor prediction volume, errors, latency, and later drift |
| Sensitive data leakage | Privacy harm | Prediction logs contain derived fields only; no IDs, bodies, or secrets |

## Privacy inventory

Lineage evidence is `data/generate_data.py`: its six `to_csv` calls write `restaurants.csv`, `customers.csv`, `orders.csv`, `anomaly_truth.csv`, `interactions.csv`, and `tickets.csv`; its two `json.dump` calls write `help_center.json` and `golden_set.json`. `train.csv`, `test.csv`, and their imputed variants are derived later by `scripts/partA_clean_and_audit.py`, not additional generator outputs.

| File | Columns/keys and classification (reason) |
|---|---|
| `restaurants.csv` | `restaurant_id` direct identifier (stable key); `cuisine`, `rating`, `avg_prep_min`, `price_tier` non-identifying (category/aggregate attributes). |
| `customers.csv` | `customer_id` direct identifier (customer key); `city` quasi-identifier (geography); `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` non-identifying (behavioral aggregates). |
| `orders.csv` | `order_id`, `customer_id`, `restaurant_id` direct identifiers (linkable keys); `order_ts`, `city` quasi-identifiers (time/geography); `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued` non-identifying (transaction, operational, contextual, or outcome fields). |
| `anomaly_truth.csv` | `order_id` direct identifier (links anomaly labels to an order). |
| `interactions.csv` | `user_id`, `restaurant_id` direct identifiers (interaction keys); `rating` non-identifying (rating value). |
| `tickets.csv` | `ticket_id` direct identifier (ticket key); `text` quasi-identifier (free text may contain identifying details); `category` non-identifying (support category). |
| `help_center.json` | `doc_id` direct identifier (document key); `text` non-identifying (policy corpus text). |
| `golden_set.json` | `question` quasi-identifier (free-text evaluation input); `expected_doc_id` direct identifier (document reference). |

Pseudonymization replaces identifiers with consistent artificial tokens while retaining linkability; anonymization removes or transforms information so individuals cannot reasonably be re-identified.

Prediction logs written by `mlops.monitoring.log_prediction` contain timestamp, model version, endpoint, derived prediction, confidence, and latency only. They contain no raw request body, customer/restaurant identifiers, personal information, secrets, or API keys; no identifiers are pseudonymized because none are logged.

## Measured Task 6 results

At threshold 0.10, test-city selection rates are Bengaluru 0.171815, Delhi 0.153333, Hyderabad 0.152582, Mumbai 0.245714, and Pune 0.167019. Demographic-parity difference is **0.093132**; equal-opportunity difference is **0.360502**; selection ratio is **0.620974**, below the 0.80 flag. These are city diagnostics, not protected-group claims; positive counts are small.

City here is a geographic operational segment/proxy, not a protected demographic attribute.

| City | Orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.171815 | 0.363636 | 0.158763 | 0.134831 |
| Delhi | 450 | 25 | 0.153333 | 0.600000 | 0.127059 | 0.217391 |
| Hyderabad | 426 | 29 | 0.152582 | 0.551724 | 0.123426 | 0.246154 |
| Mumbai | 525 | 29 | 0.245714 | 0.724138 | 0.217742 | 0.162791 |
| Pune | 473 | 41 | 0.167019 | 0.463415 | 0.138889 | 0.240506 |

| Band | Action | Orders | Per 1,000 | Actual cancellations | FN | FP | Model classification cost (₹) |
|---|---|---:|---:|---:|---:|---:|---:|
| <0.10 | No action | 1,961 | 819.816 | 74 | 74 | 0 | 8,880 |
| 0.10–<0.20 | Proactive confirmation | 305 | 127.508 | 44 | 0 | 261 | 3,915 |
| ≥0.20 | Human support call | 126 | 52.676 | 39 | 0 | 87 | 1,305 |

These are model classification costs using ₹120 per false negative and ₹15 per false positive. They reconcile to **₹14,100** across all 2,392 held-out test orders. They are not the actual financial cost of proactive confirmation or human support; those intervention costs are unavailable in the current evidence. Human review is a safeguard, never an automatic cancellation or denial. A practical mitigation is targeted review/calibration by city or risk band; its trade-off is additional support cost and possible delay, so it must be validated on larger samples before changing production behavior.
