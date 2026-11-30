# V5 跨場次驗收

本輪保留 V4 的七部原片，另以現有 Studio 原片補足兩個錄製日期。每次保留一個日期的所有攝影機與片段。各折的訓練、配對排序和門檻校準只使用其他日期。參考集保留人工盲評、原片 API 回覆和舊標註的來源，資料不足的片段保留為未定。

V5 依動態底噪重新找聲峰，以場次內的分布標準化能量，使用長時節奏基線和桌面透視校正後的位移。第一級同時使用主桌球員姿態與 2 至 4 kHz 頻帶節奏。正式門檻為五折合計保留至少 75% 的比賽，至多誤收 20% 的練球，救回至少五段原漏抓比賽並排除四段原誤收練球。第二級只對第一級通過的比賽計分。

## 重現

在研究工作樹使用現有 Python 環境，讓 `--root` 指向原始資料與 V4 收據所在的專案根目錄。`data/experiments/tt-scene-v5-cross-session-20261130` 保存凍結的場次、聲軌、幾何和 PTS 影格收據。

```bash
export TT_DISTILL_SOL_MODEL=gpt-6.2-sol TT_DISTILL_ASTRA_MODEL=gpt-6.2-astra
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_LAUNCH_BLOCKING=1
.venv/bin/python -m research.tt_scene_v5.diagnose --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare audio --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare vision --cuda --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare legacy --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare assemble --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.review plan --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare assemble --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare cadence --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.prepare pose --cuda --root "$project_root"
.venv/bin/python -m research.tt_scene_v5.train --root "$project_root" --device cuda
.venv/bin/python -m research.tt_scene_v5.report --root "$project_root"
```

`review run` 使用指定 Doppler 金鑰和 OpenAI Responses API，會消耗付費用量。它沿用鎖定的原片、請求和 US$75 帳本。完成的 ID 不重送，狀態未確認的請求保留原預留。報表的片段以原速輸出。

姿態擷取需要鎖定的 `train` 依賴組和 [TorchVision Keypoint R-CNN 權重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.keypointrcnn_resnet50_fpn.html)。放在實驗目錄 `model-cache/keypointrcnn_resnet50_fpn_coco-fc266e95.pth` 或使用 `--pose-weights` 指定檔案。程式核對 SHA-256，通過驗收後將姿態權重放在 Studio 正式 `models/v5_scene_ranker.npz` 同一目錄。

已量測原片使用 SHA-256 綁定的桌面與音訊校正。新影片以重複畫面嘗試核對球桌。缺少姿態依賴、必要權重或可靠桌面校正時，Studio 在分析警告中列出原因並使用原候選流程。
