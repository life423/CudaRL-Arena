# Does the frozen chooser use the forecasts?

After independent selection froze update +8, SHA-256 `8A2B6D895A2AEFFE403F45DD7C1163B9A4D3B268AF0040BFAC672625A8D9CC05`, native CPU inference scored the same actor twice on each saved state. The full observer supplied all fifty inputs. The second call retained identical inputs 0–34 and substituted zero only for the fifteen action forecasts. This intervention used no actuator calls, physics, policy updates or checkpoint selection.

The source had been fixed beforehand to the 1,024 lane snapshots at update +8. Of these, 975 were actionable states with reliable physical forecasts, all distinct by body position, orientation, joint angles and generalized velocities. The other 49 awaited restart or were outside a decision boundary. The source is a training snapshot and does not supply independent evidence of navigation success.

| Set | Greedy action changed | Mean absolute change in highest softmax probability |
|---|---:|---:|
| 72 mm | 22/326 | 1.40 percentage points |
| 75 mm | 14/325 | 1.34 percentage points |
| 80 mm | 11/324 | 1.55 percentage points |
| All three depths | 47/975 | 1.43 percentage points |
| Within 20 mm whole-body clearance | 11/244 | 1.18 percentage points |

In the full set the mean per-action absolute logit difference was 0.0722, the largest single logit difference was 0.4112, and the mean total variation distance between the two action distributions was 0.02645. The intact candidate chose a different greedy action from its original three-depth parent in 309/975 states. Replacing inputs with zero is a diagnostic intervention. An action flip shows dependence on the appended channels. It does not establish that the alternative would cause an impact or improve coverage. [Numerical results](by-group.csv) · [Bound actor and states](bindings.json)

