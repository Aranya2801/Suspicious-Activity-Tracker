# Experiment 2: tracking under detector noise

| condition | tracker | MOTA | IDF1 | ID sw. | recall | precision |
|---|---|---|---|---|---|---|
| clean | greedy IoU | 0.973 | 0.860 | 86 | 0.992 | 0.987 |
| clean | SORT | 0.979 | 0.965 | 6 | 0.980 | 1.000 |
| clean | SORT + distance pass | 0.980 | 0.972 | 3 | 0.980 | 1.000 |
| mild | greedy IoU | 0.897 | 0.617 | 243 | 0.942 | 0.971 |
| mild | SORT | 0.927 | 0.901 | 21 | 0.928 | 1.000 |
| mild | SORT + distance pass | 0.930 | 0.934 | 9 | 0.931 | 1.000 |
| moderate | greedy IoU | 0.755 | 0.354 | 695 | 0.874 | 0.925 |
| moderate | SORT | 0.861 | 0.804 | 53 | 0.866 | 0.999 |
| moderate | SORT + distance pass | 0.876 | 0.895 | 16 | 0.877 | 0.999 |
| hard | greedy IoU | 0.471 | 0.170 | 1468 | 0.727 | 0.825 |
| hard | SORT | 0.721 | 0.646 | 154 | 0.736 | 0.994 |
| hard | SORT + distance pass | 0.768 | 0.798 | 39 | 0.777 | 0.992 |
| very hard | greedy IoU | 0.138 | 0.090 | 2052 | 0.560 | 0.668 |
| very hard | SORT | 0.517 | 0.454 | 320 | 0.557 | 0.970 |
| very hard | SORT + distance pass | 0.631 | 0.691 | 61 | 0.660 | 0.964 |
