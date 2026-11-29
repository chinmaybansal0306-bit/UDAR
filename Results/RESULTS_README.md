# Results

The CSV files contain the recorded project evaluation summaries.

- UDARNet pixel metrics: paired PSNR/SSIM on Test A and Test B.
- Detector-consistency summaries: YOLO predictions on clean frames are pseudo-reference detections, not human annotations.
- Classical inpainting methods were compared with the unprocessed rainy baseline; the rainy baseline had the highest combined micro-F1.

No UDARNet detector-consistency value is claimed because the supplied recorded detector summary does not include a UDARNet row. No model checkpoint, dataset, or YOLO weights are distributed in this repository. The scripts require those inputs locally.
