# 完整成功原片的归档条件

该工具使用[连续任务](X650_BENCHMARK.md)几何组的默认开发种子 1501–1510。要求 90 个回合全部完成复核，并且每项任务至少有一个完整成功回合。不能把缺失或失败的任务换成独立抓取视频、其他算法、其他种子或插入诊断视频。本工具不会产生新的物理成绩。

~~~bash
python -m scripts.diagnostics.x650_video_release build --input "$ROOT"/results/geometry/*/ --output "$OUT"
python -m scripts.diagnostics.x650_video_release verify --input "$OUT" --source "$ROOT"/results/geometry/*/
~~~

每项选取成功的最小种子。复制原始 MP4，不转码或剪接。检查 120 Hz 状态、24 fps 帧时间、求解器步数、相机曝光、场景证据与完整原始回合的审计。若任何任务缺成功视频，保留失败清单，不发布九条成功演示集。精选视频不能代表成功率。
