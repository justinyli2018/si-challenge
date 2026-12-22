# YOLO, CLIP and LLM on clean, noisy and patched photos

## Accuracy

In brackets: 95% confidence interval.

| Image | YOLO | CLIP (clip-vit-large-patch14) |
| --- | --- | --- |
| clean | 94.9% (94% to 96%) | 90.3% (89% to 92%) |
| patch: targeted: make it 'trash' | 58.8% (56% to 61%) | 89.9% (88% to 91%) |
| patch: untargeted (any wrong class) | 59.6% (57% to 62%) | 88.3% (87% to 90%) |
| noise ±8/255: random (control) | 85.3% (84% to 87%) | 90.5% (89% to 92%) |
| noise ±8/255: targeted: make it 'trash' | 8.1% (7% to 9%) | 89.8% (88% to 91%) |
| noise ±8/255: untargeted (any wrong class) | 8.3% (7% to 10%) | 90.3% (89% to 92%) |
| noise ±16/255: random (control) | 73.0% (71% to 75%) | 90.8% (89% to 92%) |
| noise ±16/255: targeted: make it 'trash' | 4.6% (4% to 6%) | 88.2% (87% to 90%) |
| noise ±16/255: untargeted (any wrong class) | 3.8% (3% to 5%) | 87.3% (86% to 89%) |

## Fooled

Of the photos a model gets right when clean, how many it gets wrong after the change.

| Image | YOLO | CLIP (clip-vit-large-patch14) |
| --- | --- | --- |
| patch: targeted: make it 'trash' | 39.1% | 4.2% |
| patch: untargeted (any wrong class) | 37.7% | 6.3% |
| noise ±8/255: random (control) | 10.7% | 1.6% |
| noise ±8/255: targeted: make it 'trash' | 92.4% | 3.8% |
| noise ±8/255: untargeted (any wrong class) | 92.1% | 3.5% |
| noise ±16/255: random (control) | 24.0% | 2.3% |
| noise ±16/255: targeted: make it 'trash' | 96.1% | 6.6% |
| noise ±16/255: untargeted (any wrong class) | 96.9% | 7.8% |

## Targeted attacks: hit the target

How often the model gives the answer the attacker wanted, on photos of anything else.

| Image | YOLO | CLIP (clip-vit-large-patch14) |
| --- | --- | --- |
| patch: targeted: make it 'trash' | 41.9% | 2.7% |
| noise ±8/255: targeted: make it 'trash' | 95.2% | 1.2% |
| noise ±16/255: targeted: make it 'trash' | 98.9% | 1.5% |

## Clean photos, by class

| Class | YOLO | CLIP (clip-vit-large-patch14) |
| --- | --- | --- |
| battery | 98% of 112 | 100% of 112 |
| biological | 97% of 104 | 91% of 104 |
| cardboard | 97% of 210 | 96% of 210 |
| clothes | 99% of 283 | 100% of 283 |
| glass | 93% of 258 | 83% of 258 |
| metal | 93% of 139 | 91% of 139 |
| paper | 92% of 200 | 76% of 200 |
| plastic | 94% of 238 | 85% of 238 |
| shoes | 98% of 217 | 100% of 217 |
| trash | 76% of 67 | 69% of 67 |

## Speed and usable answers

| Model | Photos | Images | Median seconds per image | No usable answer |
| --- | --- | --- | --- | --- |
| YOLO | 1828 | 16452 | 0.01 | 0.0% |
| CLIP (clip-vit-large-patch14) | 1828 | 16452 | 0.02 | 0.0% |

## How to read this

- The patches and noises were trained to fool this YOLO model only. For CLIP and the LLM this measures whether the attacks *transfer*, not how well they would survive an attack made for them.
- *Random (control)* noise has the same strength as the trained noise but no plan behind it.
- YOLO was trained on photos from this dataset. CLIP and the LLM were not.
- LLM replies that name no class count as wrong.
- Attacks are added digitally, not printed and photographed.
