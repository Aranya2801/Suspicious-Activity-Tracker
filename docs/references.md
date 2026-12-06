# References

Papers the design leans on, and where in the code each one shows up.

## Tracking

1. A. Bewley, Z. Ge, L. Ott, F. Ramos and B. Upcroft. Simple online and realtime tracking. ICIP 2016. arXiv:1602.00763.
   Kalman box state and Hungarian IoU matching in `ai_models/tracking/kalman.py` and `sort_tracker.py`. The noise settings are taken from the reference implementation.
2. N. Wojke, A. Bewley and D. Paulus. Simple online and realtime tracking with a deep association metric. ICIP 2017. arXiv:1703.07402.
   Not implemented (no appearance model here); listed because it is the obvious next step for crowded scenes.
3. Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu and X. Wang. ByteTrack: multi-object tracking by associating every detection box. ECCV 2022. arXiv:2110.06864.
   The idea of a second association pass over what the first pass left unmatched. ByteTrack does it on low-confidence boxes; `SortTracker` does it on centre distance.
4. J. Cao, J. Pang, X. Weng, R. Khirodkar and K. Kitani. Observation-centric SORT: rethinking SORT for robust multi-object tracking. CVPR 2023. arXiv:2203.14360.
   Discusses SORT's failure on fast and non-linear motion, the same problem the distance pass works around.
5. K. Bernardin and R. Stiefelhagen. Evaluating multiple object tracking performance: the CLEAR MOT metrics. EURASIP Journal on Image and Video Processing, 2008.
   MOTA in `ai_models/eval/metrics.py`.
6. E. Ristani, F. Solera, R. Zou, R. Cucchiara and C. Tomasi. Performance measures and a data set for multi-target, multi-camera tracking. ECCV Workshops 2016. arXiv:1609.01775.
   IDF1 in `ai_models/eval/metrics.py`.

## Detection

7. Z. Zivkovic. Improved adaptive Gaussian mixture model for background subtraction. ICPR 2004.
   The MOG2 subtractor behind `MotionDetector` (via OpenCV).
8. G. Jocher, A. Chaurasia and J. Qiu. Ultralytics YOLOv8, 2023. https://github.com/ultralytics/ultralytics
   Optional `YoloDetector`.

## Anomaly detection

9. F. T. Liu, K. M. Ting and Z.-H. Zhou. Isolation forest. ICDM 2008.
10. M. M. Breunig, H.-P. Kriegel, R. T. Ng and J. Sander. LOF: identifying density-based local outliers. SIGMOD 2000.
11. B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola and R. C. Williamson. Estimating the support of a high-dimensional distribution. Neural Computation 13(7), 2001.
12. O. Ledoit and M. Wolf. A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis 88(2), 2004.
    Shrunk covariance in the Gaussian baseline.

(9) to (12) are the one-class models compared in experiment 1, all through scikit-learn.

## Trajectory analysis and video anomaly detection

13. B. T. Morris and M. M. Trivedi. A survey of vision-based trajectory learning and analysis for surveillance. IEEE Transactions on Circuits and Systems for Video Technology 18(8), 2008.
    Background for the occupancy / motion-direction prior (`ScenePrior`).
14. R. Arroyo, J. J. Yebes, L. M. Bergasa, I. G. Daza and J. Almazán. Expert video-surveillance system for real-time detection of suspicious behaviors in shopping malls. Expert Systems with Applications 42(21), 2015.
    Rule-based loitering and zone detection on tracks; close to the rule baseline here.
15. R. Morais, V. Le, T. Tran, B. Saha, M. Mansour and S. Venkatesh. Learning regularity in skeleton trajectories for anomaly detection in videos. CVPR 2019.
    Learned anomaly scoring on per-person trajectories (of skeletons, not foot points).
16. W. Li, V. Mahadevan and N. Vasconcelos. Anomaly detection and localization in crowded scenes. IEEE TPAMI 36(1), 2014. (UCSD Ped1/Ped2)
17. C. Lu, J. Shi and J. Jia. Abnormal event detection at 150 FPS in MATLAB. ICCV 2013. (CUHK Avenue)
18. W. Luo, W. Liu and S. Gao. A revisit of sparse coding based anomaly detection in stacked RNN framework. ICCV 2017. (ShanghaiTech Campus)

(16) to (18) are the usual video anomaly benchmarks. They are not used here because their labels are per frame or per pixel, not per person and behaviour; see "Why a simulator" in the README.
