"""Proposed method (frozen plan Section 2, P2 + P1; amendment v4 draft for top-k alignment and offline support rotation).

Modules:
* ``foreground``            plan Section 2.1, PCA foreground on the token grid;
* ``geometry``              similarity transforms in token units, RANSAC + Umeyama;
* ``pose_canonicalizer``    plan Sections 2.2-2.3 (C8 search, mutual NN, RANSAC, confidence, warping);
* ``instance_matcher``      plan Section 2.4 (multi-instance categories);
* ``region_calibrator``     plan Section 2.6 (local nominal scale sigma);
* ``position_aware_scorer`` plan Section 2.5 (agnostic / position-aware / calibrated / fused scores).
"""
