# 50 Interview Questions and Answers: TimeSeries-ECL

Answers are written the way you would say them. The numbers come from the 10-epoch runs in [`review/`](review) unless stated otherwise. See the [README](README.md) for full tables.

**Numbers to remember**

| Fact | Value |
|---|---|
| Data | 27,769 hourly points, one household, 2021 to 2024 |
| Input and output | 720 hours in; 1, 8, 16, 24 hours out |
| Parameters | TimeBase 193, +Informer about 18K, +PMFormer about 342K |
| 1h test MSE | TimeBase 0.313, +Informer 0.307, +PMFormer **0.206** |
| PMFormer MSE gain | 34.2%, 7.8%, 4.4%, 2.6% at 1, 8, 16, 24h |

## A. Project Overview

**1. Explain your project in one minute.**
I forecast a household's electricity use 1 to 24 hours ahead. I started from TimeBase, a model with 193 parameters that captures the daily pattern but ignores the most recent hours. I added a small attention branch that learns only the correction, controlled by a learned gate. The best version, TimeBase+PMFormer, cut 1-hour test MSE by 34% and improved every horizon.

**2. What problem were you solving, and why does it matter?**
Single-household load is noisy because individual appliances dominate it. Better short-term forecasts help with demand response, battery and solar scheduling, and lower energy costs.

**3. What was your research question?**
Can a lightweight model like TimeBase be improved by a branch that learns its errors, while TimeBase remains the main forecaster?

**4. What is the key insight of the project?**
TimeBase predicts each hour from the same hour on earlier days, so it cannot react to the last few hours. The residual branch fills that gap. This is why the gain is large at 1 hour and small at 24.

**5. What is your own contribution?**
The gated residual design that joins TimeBase to an encoder, the two versions of it, and a comparison at four horizons. The TimeBase, Informer and PMFormer ideas come from their papers, and my encoder branches are simplified versions of them.

**6. Why not simply use a bigger Transformer?**
The daily pattern is simple and TimeBase already captures it cheaply. Learning only the remaining error is an easier task, and starting from a trained TimeBase gives a safe starting point.

## B. Data and Preprocessing

**7. Describe the dataset.**
It has 111,068 readings at 15-minute intervals from March 2021 to May 2024. I use the consumption column in kW. After cleaning and hourly averaging there are 27,769 points.

**8. How did you handle missing and duplicate data?**
Duplicate timestamps were averaged. I rebuilt the full 15-minute timeline, found 17 missing timestamps and filled them by linear interpolation. With so few gaps the effect is negligible.

**9. Why aggregate to hourly values?**
It reduces noise, matches the forecasting horizons and makes one day exactly 24 steps, which suits TimeBase's segments. The cost is that short appliance spikes are smoothed out.

**10. How did you split the data, and why not randomly?**
Chronologically: 70% train, 10% validation, 20% test. A random split would place future values in training, and overlapping windows would leak almost identical samples into the test set.

**11. How did you prevent data leakage?**
The split is chronological, and the mean and standard deviation come from training data only. Validation and test inputs do reach back 720 hours into the previous split, but that is past information available at prediction time. Their targets stay inside their own split.

**12. Why standardise the data?**
It keeps inputs on a stable scale for optimisation. Predictions are converted back to kW before computing metrics, so the errors have real meaning.

**13. Why use 720 hours of input?**
It is 30 days, so the model sees 30 examples of each hour of the day and about four weekly cycles.

**14. How are training samples created?**
With a sliding window: 720 hours in, the next `H` hours as the target, then move one hour forward. For the 1-hour horizon that gives 18,718 training windows.

**15. Why is test error so much larger than validation error?**
The periods differ. Validation is May to September 2023, while test is September to May and includes winter. The standard deviation is 0.24 kW in validation and 0.65 kW in test. It is seasonal distribution shift, so the two errors should not be compared directly.

## C. TimeBase

**16. How does TimeBase work?**
It reshapes 720 hours into 30 days by 24 hours. One linear layer compresses the 30 days into 6 basis components, and a second maps those to the future segment. The same weights are shared across all 24 hour positions.

**17. Why does TimeBase have exactly 193 parameters?**
The first layer maps 30 to 6: 30 × 6 + 6 = 186. The second maps 6 to 1: 6 + 1 = 7. The total is 193, and it is the same for every horizon because all of them fit within one 24-hour segment.

**18. What does "low-rank structure" mean here?**
Daily profiles are similar, so a matrix of 30 days can be approximated by a few underlying patterns. Most of the information sits in a small number of components.

**19. What is the orthogonality loss?**
It penalises similarity between basis components. I normalise each one, compute all pairwise dot products and penalise the squared off-diagonal values. It is weighted by 0.02, so MSE remains the main objective.

**20. What is TimeBase's main weakness here?**
To predict the next hour, the newest value it uses is 24 hours before the target. If someone switched on a heater an hour ago, it cannot respond. That is why its MSE is about 0.31 at every horizon, even 1 hour.

**21. Are six basis components really needed in your setup?**
Probably not. All my horizons fit in one output segment, and there is no non-linearity between the layers. The two layers therefore reduce to one weighted sum over 30 days plus a bias. Several components matter more when forecasting many future segments.

## D. Transformers, Informer and PMFormer

**22. Explain self-attention.**
Each token creates a query, a key and a value. Comparing queries with keys gives weights, and the output is the weighted sum of values: `softmax(QK^T / sqrt(d)) V`. It lets any time step use information from any other.

**23. What does Informer improve over a standard Transformer?**
Full attention costs O(L²). Informer's ProbSparse attention keeps only the most informative queries, for about O(L log L). It also shortens the sequence between layers by distillation, and its decoder predicts all steps in one pass.

**24. What is distillation in Informer?**
A convolution and max-pooling step between encoder layers that roughly halves the sequence length. It is not the teacher-student kind of knowledge distillation.

**25. Is your TimeBase+Informer branch a full Informer?**
No, it is Informer-style. It uses convolutional tokens and one standard Transformer layer with full attention. With one layer the distillation step is inactive. The standalone Informer baseline notebook does implement ProbSparse attention and distillation.

**26. What is the idea behind PMFormer?**
It builds on Informer by attending over patches and multiple time scales instead of single points. My script version keeps the patch idea: 24-hour patches, attention, a convolution and a feed-forward layer. It does not include the paper's sparse multi-scale attention.

**27. Why use patches?**
A single hourly value carries little meaning, while a day-long patch describes a pattern. Patches also cut 720 tokens to 30, so full attention is cheap.

**28. Why do these models need positional encoding?**
Attention alone does not know the order of its inputs. The Informer branch uses fixed sinusoidal encodings, and the PMFormer branch learns its positions.

**29. How do Autoformer, FEDformer and PatchTST differ?**
Autoformer splits trend from seasonality and uses auto-correlation. FEDformer works in the frequency domain. PatchTST attends over patches of the series. My notebooks use compact versions that keep the main idea of each; for example, my Autoformer uses standard attention rather than auto-correlation.

## E. Hybrid Design and Training

**30. Write the hybrid equation and explain it.**
`forecast = TimeBase(x) + sigmoid(g) × Encoder(x)`. TimeBase gives the main forecast, the encoder gives a correction, and `g` is one learned number that sets the correction's strength between 0 and 1.

**31. Why use a gate instead of plain addition?**
It limits the new branch at the start, so an untrained encoder cannot damage a good forecast. The gate starts near 0.18 for Informer and 0.03 for PMFormer.

**32. The PMFormer gate stays near 0.03. Does that mean the branch is unused?**
No. The encoder's last layer can grow to compensate for a small gate. Test MSE falls 34% at 1 hour, so the branch clearly contributes. The gate value alone does not measure importance.

**33. Why initialise the hybrid from a trained TimeBase?**
It starts near the baseline's performance, and the branch can focus on the remaining error. One caveat is that the hybrid gets more total training than the baseline. TimeBase had already levelled off, so I do not expect that to explain a 34% gain, but a longer-trained baseline would be the proper control.

**34. Which loss and optimiser did you use?**
MSE plus 0.02 times the orthogonality penalty, with AdamW, cosine learning-rate decay and gradient clipping at 1.0. Different parts have their own learning rates; in the Informer hybrid the pretrained TimeBase part uses a lower one than the encoder.

**35. How did you control overfitting?**
Dropout of 0.1, weight decay on the hybrids, gradient clipping, a small initial gate, and selecting the weights with the best validation MSE. Test data is never used for selection.

**36. Is your forecasting recursive or direct?**
Direct. A separate model is trained for each horizon and outputs all its steps at once. This avoids errors building up step by step, at the cost of training several models.

## F. Results and Evaluation

**37. What are your main results?**
TimeBase+PMFormer is best at all four horizons. Its MSE gains over TimeBase are 34.2%, 7.8%, 4.4% and 2.6% at 1, 8, 16 and 24 hours. TimeBase+Informer gains 1.2% to 3.4%.

**38. Why does the gain shrink at longer horizons?**
The last few hours say a lot about the next hour but little about tomorrow. Further ahead, the daily pattern carries most of the predictable signal, and TimeBase already has that.

**39. Why did PMFormer beat Informer in your scripts?**
Mainly input access, I believe. My Informer branch uses kernel 5 with stride 12, so it skips 7 of every 12 hours and never sees the last 9. PMFormer reads every hour and keeps all patch tokens. So I do not claim PMFormer is better in general.

**40. What evidence supports that explanation?**
In the notebook version, a simple Transformer branch reading the last 48 hours reached 0.194 MSE at 1 hour, close to PMFormer's 0.189 there. Training settings also differed, so the clean test is to change only the kernel size and rerun.

**41. Which metrics did you use, and why several?**
MSE and RMSE punish large errors such as missed peaks. MAE gives the typical error in kW. R2 shows the share of variance explained, and MSLE reduces the weight of large values. No single metric covers everything.

**42. Why is MAPE above 100%?**
MAPE divides by the actual load, which is often near zero in one home. Missing 0.05 kW by 0.1 kW is already a 200% error. I exclude loads below 0.01 kW, but it is still unreliable, so I rely on MSE and MAE.

**43. An R2 of 0.51 looks low. Is the model good?**
It is moderate, and reasonable for one household using only past load, because human behaviour is partly random. It doubles the baseline's 0.25. At 24 hours it is only 0.28, so there is clear room to improve.

**44. Did you compare with naive forecasts?**
Yes. At 1 hour, repeating the last value gives 0.271 MSE, which beats plain TimeBase and TimeBase+Informer. PMFormer beats it clearly on MSE at 0.206 but is slightly worse on MAE, 0.293 against 0.290. From 8 hours on, the trained models beat all the naive methods I tested.

**45. Why did you choose Informer after the baseline stage? Was it fair?**
It had the best average error and won 7 of 8 comparisons. It was not a controlled test, though: Informer had 720 hours of input and calendar features, while the others had 24 hours and load only. I treat it as a screening step.

## G. Critical Thinking and Next Steps

**46. What are the main limitations?**
One household, one seed, no weather or calendar inputs in the hybrids, baselines with different settings, and an Informer branch that skips recent hours.

**47. How would you check that the improvement is real?**
Run several seeds and report mean and standard deviation, test on more households, use rolling-origin evaluation, and apply a Diebold-Mariano test. The 34% gain is large, but the 1% to 3% gains need this before I would call them significant.

**48. Is 342K parameters worth it compared with 193?**
It depends on the use. At 1 hour, a 34% lower MSE justifies it, and 342K is still a small model. For 24-hour forecasts, 2.6% may not be worth about 1,800 times more parameters, especially on a smart meter.

**49. How would you deploy this?**
Save the model with its training mean and standard deviation, keep a rolling buffer of 720 hourly readings, and forecast every hour. I would monitor error against a naive forecast, retrain as seasons change, and fall back to the naive forecast if data is missing.

**50. What went wrong, and what did you learn?**
While finalising the project I found that the older 5-epoch loss values in the README did not match the training logs. TimeBase validation loss was listed as 0.13, but the logs level off near 0.29. Autoformer's MSE and MAE were also swapped at three horizons. I corrected both and now report only numbers that trace to saved outputs. The lesson is to generate tables directly from logs and always include a naive baseline.
