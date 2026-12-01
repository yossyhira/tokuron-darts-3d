3D target position measurement - printable assets and Codex plan prompt

1. Print charuco_calibration_A4_7x10_24mm.pdf on A4 at 100% (no scaling), 1 sheet.
2. Print aruco_4markers_A4_150mm.pdf on A4 at 100% (no scaling), 4 sheets.
3. Measure the printed 100 mm reference line and 150 mm BLACK SQUARE edge.
4. Attach marker IDs 40 top-left, 41 top-right, 42 bottom-left, 43 bottom-right
   of the 750 mm circular target on a RIGID support.
5. Measure per-ID X/Y/Z distances from target front center as in
   measurement_guide_XYZ_A4.pdf (2 pages).
6. Fill all null values in geometry_config.yaml with real measured millimeters.
7. Attach the files in this folder to your Codex workspace and paste
   Codex_PLAN_prompt.md into Plan mode.
8. In Plan mode NO CODE IMPLEMENTATION until you approve the design.
9. The ChArUco board (IDs 0-34) is used only when calibrating the camera;
   target ArUco IDs 40-43 are used only in repeated D-key measurements.
   Never use IDs 0-3 as target markers or as PnP correspondences.
10. Measuring X/Y/Z in the robot coordinate system is a separate calibration.

IMPORTANT: Printing and monitor display are different. Always print PDFs at
actual size (100%), verify scale with a physical ruler, and do not use page-fit.
