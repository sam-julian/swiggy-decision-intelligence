Domain: Support

# Swiggy Support Decision Intelligence

End-to-end statistical inference, ticket escalation classification, ticket segmentation, and neural network sizing built from scratch in Python and NumPy on synthetic customer-support records.

## How to run

From a clean clone of the repository root:

```bash
python -m venv .venv
# On Windows PowerShell: .\.venv\Scripts\Activate.ps1
# On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
python part1.py
python part2.py
python part3.py
python part4.py
```

`generate_data.py` writes `data/records.csv` and prints `800 10 170 7cb48ef89914049d76954530b6482e04`. Running `part1.py` through `part4.py` regenerates all files in `outputs/`.

## Part 1 findings

- **R1.1 (Planning assumption test):** Null hypothesis `H0: mu = 8.0` minutes is rejected (`reject_h0 = yes`) because `z_stat = 2.8930` exceeds the two-tailed critical value `1.96` (`alpha = 0.05`). A Type I error here means concluding that Swiggy's true average ticket resolution time differs from `8.0` minutes when the true population mean is actually `8.0` minutes, triggering unnecessary shift and staffing changes. The observed gap `mean_value - 8.0` is `0.9382` minutes (about `56` seconds, or `11.7%` above plan), which matters in practice for agent capacity and SLA planning across large support queues.
- **R1.2 (Sample sizing):** Estimating the average resolution time within `E = 0.5` minutes (30 seconds) at 95% confidence requires `n_required = 1293` tickets, compared with `800` rows currently available (whose 95% CI half-width is `1.96 * 0.3243 = 0.6356` minutes). The planning team needs `493` additional sampled tickets to meet the half-minute precision target.
- **R1.3 (Gradient descent vs. closed form):** The final slope difference is `gd_slope_gap = 0.0000`. Gradient descent reached the exact closed-form OLS line because linear regression on one standardised predictor has a smooth, strictly convex MSE objective with a unique global minimum that `eta = 0.1` converges to within 500 batch updates.
- **R1.4 (Residual funnel and log remedy):** The raw linear model shows a strong heteroscedastic funnel, with `resid_sd_ratio_raw = 3.7525` (`resid_sd_upper_raw = 8.6891` vs. `resid_sd_lower_raw = 2.3155`). Modeling `ln(resolution_minutes) ~ ln(account_value_inr_thousands)` removes the funnel, lowering `resid_sd_ratio_log` to `1.0396` (`0.5369` vs. `0.5165`).
- **R1.5 (Multiple regression):** Excluding the constant `mr_beta_0 = -1.8613`, the predictors with `|beta| > 0.05` are `ln(X4)` (`1.1576`), `X2` (`earlier_ticket_count_90d`, `0.0940`), `X3` (`sla_consumed_ratio`, `0.1067`), and `X6` (`reopened_flag`, `0.1518`). Adjusted R-squared improves from `loglog_adj_r2 = 0.6561` to `mr_adj_r2 = 0.7403`, confirming that the extra ticket attributes earn their place in explaining resolution time.

## Part 2 findings

- **R2.1 (Learning-rate effect):** Ordering the 200-update training losses from lowest to highest gives `eta = 1.0` (`0.3703`) < `eta = 0.1` (`0.3776`) < `eta = 0.01` (`0.5091`). A learning rate that is too small (`0.01`) moves too slowly across 200 updates, while a well-scaled larger step (`1.0`) converges rapidly on standardised features without overshooting.
- **R2.2 (Key escalation drivers and odds ratios):** The three predictors with the largest absolute weights are `X3` (`sla_consumed_ratio`, `weight_X3 = 0.9013`), `X1` (`customer_tenure_months`, `weight_X1 = -0.5554`), and `X2` (`earlier_ticket_count_90d`, `weight_X2 = 0.5505`). Interpreting the largest odds ratio (`odds_ratio_X3 = 2.4629`): holding all other predictors fixed, each one-SD increase in the share of SLA target already consumed multiplies a ticket's odds of escalating by `2.4629`.
- **R2.3 (Accuracy trap and threshold shift):** A blind model predicting zero escalations achieves `blind_accuracy = 0.7875`, nearly matching `tau_0.5_accuracy = 0.8042` despite missing every escalation, which shows why plain accuracy is weak on imbalanced (`21.25%`) tickets. Lowering `tau` from `0.5` to `0.3` increases recall from `0.4706` to `0.7451` while lowering precision from `0.5455` to `0.4634`.
- **R2.4 (Logistic vs. KNN):** On the 240 test tickets, logistic regression at `tau = 0.3` outperforms 5-fold-CV KNN (`knn_best_k = 5`), achieving `tau_0.3_f1 = 0.5714` and `tau_0.3_recall = 0.7451` compared with `knn_f1 = 0.3696` and `knn_recall = 0.3333`.
- **R2.5 (Deployment threshold and cost):** Deploy logistic regression at `cost_tau = 0.1500`, which achieves `cost_test_at_tau = INR 6050` compared with `cost_test_at_0.5 = INR 11800` at the `0.5` threshold and `cost_test_flag_nobody = INR 20400` when no supervisor reviews are triggered. The threshold was selected strictly on the 560 training rows so that test-set cost stays an unbiased out-of-sample estimate.

## Part 3 findings

- **R3.1 (K-means elbow):** The four successive WCSS drops are `WCSS(2) - WCSS(3) = 659.8282`, `WCSS(3) - WCSS(4) = 108.0739`, `WCSS(4) - WCSS(5) = 171.0575`, and `WCSS(5) - WCSS(6) = 45.5466`. The elbow rule picks `elbow_k = 3` because `108.0739 < 0.5 * 659.8282 = 329.9141`; the drops do not shrink steadily because the pinned starting rows produce one reproducible local solution rather than necessarily the global optimum for every `K`.
- **R3.2 (Ticket behaviour segments):**
  - **Segment A — Fast-Resolved Low-SLA Tickets (`322` tickets):** Low repeat contacts (`mean_X2 = 1.9503`), low SLA consumed (`mean_X3 = 0.2250`), high satisfaction (`62.1584`), shortest resolution (`mean_value = 3.5976` minutes), and `outcome_rate = 0.0186`. Action: Route through standard automated and L1 self-service workflows without supervisor intervention.
  - **Segment B — High-Value Repeat-Contact Complex Tickets (`255` tickets):** Highest repeat contacts (`mean_X2 = 6.0706`), highest account value (`mean_X4 = 28.7192` thousand INR), longest resolution (`mean_value = 17.1248` minutes), moderate SLA consumed (`0.4534`), `outcome_rate = 0.2353`. Action: Fast-track straight to senior L2 specialists on arrival to stop repeated follow-up tickets.
  - **Segment C — High-SLA-Wait Escalation-Prone Tickets (`223` tickets):** Highest SLA consumed (`mean_X3 = 0.7118`), lowest satisfaction (`38.5215`), `mean_value = 7.2883` minutes, and the **highest escalation rate (`outcome_rate = 0.4664`)**. Action: Trigger automatic priority supervisor review whenever SLA consumption crosses 50% to catch escalations early.
- **R3.3 (Hierarchical clustering disagreement):** At the largest-gap cut, single linkage produces `4` clusters (`{E2, E3, E6}`, `{E1}`, `{E4}`, `{E5}`) while complete linkage produces `2` clusters (`{E1, E4, E5}`, `{E2, E3, E6}`). Single linkage measures proximity by the closest member pair (chaining `{E2, E3, E6}` at `1.4000` and leaving a `1.4000` jump before `{E4, E5}` merge at `2.8000`), whereas complete linkage uses the farthest pair so the between-group diameter jump (`7.9000` vs. `2.9000`) dominates and splits the cohorts into two compact groups.
- **R3.4 (PCA):** After standardising `X1`–`X5`, the mean vector in Task 3.5 Step 1 is all zeros (`[0, 0, 0, 0, 0]`). PC1 (`eigenvalue_1 = 2.6136`, `52.27%` of variance) contrasts higher tenure (`pc1_loading_X1 = 0.5317`) and satisfaction (`pc1_loading_X5 = 0.4418`) against higher SLA consumption (`pc1_loading_X3 = -0.5187`), repeat tickets (`pc1_loading_X2 = -0.4100`), and account value (`pc1_loading_X4 = -0.2916`). Keeping at least 80% of variance requires `components_for_80pct = 3` components (`cumulative_ratio_3 = 0.8616`). Segment PC1 means separate the queue cleanly: Segment A averages `+1.7773`, Segment B `-0.7831`, and Segment C `-1.6709`.

## Part 4 findings

- **R4.1 (Split purity and overfitting):** Split `S4` (`customer_tenure_months <= 24`) achieves the highest info gain (`0.1252`) and Gini gain (`0.0606`) because it separates newer tickets with a `45.74%` escalation rate (`86` of `188`) from tenured tickets at `8.87%` (`33` of `372`). Growing a tree until every leaf is pure memorises random label noise in tiny sub-nodes and hurts test performance; setting a stopping rule such as `max_depth` or `min_samples_leaf` prevents overfitting.
- **R4.2 (Single models vs. voting):** Among the five Task 4.2 models, I would ship `logistic` (`f1 = 0.5714`, `recall = 0.7451`). Combining models did not help: `hard_vote` (`f1 = 0.5344`, `recall = 0.6863`) and `soft_vote` (`f1 = 0.5507`, `recall = 0.7451`) both fell below `logistic` alone because weaker `knn` (`f1 = 0.3696`, `recall = 0.3333`) and `stump` (`f1 = 0.5532`, `recall = 0.7647`) predictions reduced precision.
- **R4.3 (AdaBoost weighting):** After round 1 normalisation, the two misclassified tickets (points 3 and 7) carry `0.2500` each for a total weight of `0.5000`. Round 2 trusts `h2` (`round2_alpha = 0.8047`) more than round 1 trusted `h1` (`round1_alpha = 0.5493`) because `h2` achieves a lower weighted error (`round2_error = 0.1667`) on the updated weights than `h1` achieved (`round1_error = 0.2500`).
- **R4.4 (Neural network sizing and depth):**

| Layer (Model A Option 2 CNN) | Output Shape (H × W × D) | Parameters |
|---|---|---|
| Input | `28 × 28 × 1` | `0` |
| `cnn_conv1` (5×5, 6 filters, s1, p2) + ReLU | `28 × 28 × 6` | `156` |
| MaxPool 1 (2×2, s2) | `14 × 14 × 6` | `0` |
| `cnn_conv2` (5×5, 16 filters, s1, p0) + ReLU | `10 × 10 × 16` | `2416` |
| MaxPool 2 (2×2, s2) | `5 × 5 × 16` | `0` |
| Flatten | `400` | `0` |
| `cnn_dense1` (32 neurons) + ReLU | `32` | `12832` |
| `cnn_dense2` (10 neurons) | `10` | `330` |

For Model B, the parameter matrix shapes are `W_xh: 128 × 64`, `W_hh: 128 × 128`, and `W_hy: 16 × 128`, and `rnn_total = 26768` stays constant as ticket text sequences grow longer because the exact same recurrent matrices and biases are shared across every time step. For 10-class issue photo classification, use `ReLU` in hidden layers and `Softmax` at the output with categorical cross-entropy loss. A very deep plain network can stop learning in its early layers when repeated multiplication of small derivatives shrinks backpropagated gradients toward zero (vanishing gradients); adding skip connections provides a direct identity shortcut so gradients reach early layers intact.

## Model-choice memo

**To:** Head of Customer-Support Operations Team  
**Subject:** Production Escalation-Alert Model Recommendation  

I recommend deploying **logistic regression** (`logistic` from Task 4.2) to flag tickets likely to escalate to a senior team. On the 240-ticket test set, it delivered the highest F1 score (`0.5714`, `recall = 0.7451` at `tau = 0.3` and `test_bce = 0.3818`), outperforming 5-nearest-neighbours (`f1 = 0.3696`), the single-split stump (`f1 = 0.5532`), hard voting (`f1 = 0.5344`), and soft voting (`f1 = 0.5507`).

For supervisor-review alerting, I recommend setting the probability threshold to **`cost_tau = 0.1500`**, chosen solely on the 560 training tickets. At `tau = 0.1500`, total test-set cost is **`INR 6050`**, cutting escalation and review losses nearly in half versus the logistic regression comparator at `tau = 0.5` (`INR 11800`) and saving `INR 14350` compared with flagging nobody (`INR 20400`).

**Key limitation:** These figures rely on 800 synthetic tickets evaluated on a single 240-ticket test split with only `51` actual escalations, and assume fixed costs of `INR 50` per unneeded supervisor review and `INR 400` per missed escalation.

Neither Model B (ticket-text RNN, `26768` parameters) nor Model A (order-photo CNN, `15734` parameters) should be built before the structured logistic model is in production, because structured SLA and ticket metadata already capture immediate rupee savings at low complexity.

## Limitations

1. **Synthetic data assumptions:** All 800 rows come from `generate_data.py` with clean Gaussian/log-normal latent clusters and stationary log-odds, omitting real Swiggy peak-hour spikes, restaurant outages, and missing fields.
2. **Single 70/30 split and small test positive count:** Evaluation rests on one 240-ticket holdout set containing only `51` escalations, so confusion-matrix counts and rupee savings carry sampling variance.
3. **Uniform cost ratio:** Threshold selection at `cost_tau = 0.1500` treats every missed escalation as `INR 400` and every review as `INR 50`, ignoring higher goodwill stakes on Segment B high-value accounts.
4. **No live queue trial:** Results come from offline static data rather than an online A/B test measuring actual supervisor workload and escalation reduction.
