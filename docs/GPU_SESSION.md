# FA-Hexa 历史实验的常驻 GPU

X650 的独立进程无法共用这里的显存缓存。新任务请用[多卡并行](X650_PARALLEL.md)，结束时由各仿真进程释放显存。

适用于 Linux 服务器上的 Isaac Lab。让九个专家、Geometry Search、阶段重放和现场重试在同一个进程里串行运行。任务结束后，进程等待下一次请求，直到收到停止指令或进程退出。默认评测仍逐次启动独立进程。

## 使用

以下命令在同一个项目目录和同一个服务器账号下执行。先用 `nvidia-smi` 选择空闲卡。示例用物理卡 0，`--gpu` 必须放在最前面。

```bash
E=./scripts/evaluate-grasps.sh
G=0
mkdir -p runs
D=$(mktemp -d "$PWD/runs/v5-XXXXXX")
nohup "$E" --gpu "$G" session start --target-gib 20 > "$D/kit.log" 2>&1 < /dev/null &
echo "PID $!  log $D/kit.log"
"$E" --gpu "$G" session status
```

启动时先看到 `starting`，等到 `idle` 就可以提交，执行时显示 `running`。启动命令刚返回时也可能先看到上一次的 `stopped`，可重新查状态和日志。下面前两条命令分别测量单次抓取和允许重试的全程交付。后者复用前者的初始观测，每次尝试沿用当前回合的实际世界状态。

```bash
"$E" --gpu "$G" --resident --unified --jobs I1 --seeds 101 --stages grasp --output-dir "$D/first"
"$E" --gpu "$G" --resident --unified --jobs I1 --seeds 101 --references-from "$D/first" \
  --grasp-retries 1 --video --output-dir "$D/recovery"
./scripts/evaluate-grasps.sh --gpu "$G" --unified --expert I3 --resident --output-dir "$D/I3"
"$E" --gpu "$G" session status
```

## 断开 SSH

上面的 [nohup](https://www.man7.org/linux/man-pages/man1/nohup.1p.html) 让进程忽略挂断信号。三个标准流也都脱离了终端。用另一条 SSH 连接进入同一个目录后，直接查状态即可。比较 PID、GPU UUID 和已完成请求数，无需重新执行 `session start`。

```bash
./scripts/evaluate-grasps.sh --gpu 0 session status
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv
```

仿真进程和提交命令有各自的生命周期。需要在断线后继续收集结果、写报告或提交下一条请求时，也把整个提交命令放到后台。以下示例在已启动会话的项目根目录中执行。

```bash
mkdir -p runs
D=$(mktemp -d "$PWD/runs/job-XXXXXX")
nohup ./scripts/evaluate-grasps.sh --gpu 0 --unified --expert K1 --resident --output-dir "$D/K1" \
  > "$D/client.log" 2>&1 < /dev/null &
```

正常结束、抓取失败和现场重试均可继续使用该会话。进程退出会释放其显存。若状态为 `stopped`，请查看启动日志和对应回合的 `worker.log`。进程异常、超时、主机重启或系统主动清理登录会话都可能导致退出。检查整卡余量再重启，新 PID 会有新的缓存池。

需要释放时才执行下列命令。运行中的请求可以先完成。确认状态为 `stopped`，再用 `nvidia-smi` 确认该 PID 已退出。

```bash
./scripts/evaluate-grasps.sh --gpu 0 session stop
./scripts/evaluate-grasps.sh --gpu 0 session status
```

## 怎样核实复用

- `manifest.json` 的 `session` 保存物理 GPU UUID、PID、运行代码和任务目录摘要。每个实际运行的 `reference` 或方法子目录还有 `session.json`，记录该进程内的请求序号和前后内存。单个作业如果先采集参考再执行方法，通常会产生两次请求。
- `process_mib` 是 NVML 报告的本进程占用，`free_mib` 为整卡余量。状态查询的 `current` 是查询时的读数，`memory` 是最近完成初始化或运行后的采样。
- `torch_mib` 是 PyTorch 缓存分配器保留的总量，包含当前张量占用的 `tensors_mib`。这两项不能相加。对照 `before` 与 `after`，若张量分配次数 `allocations` 增长，`device_alloc`、`device_free` 不变，表示这批张量在已有池内反复使用内存。计数仅覆盖 PyTorch。详见 [PyTorch 内存统计](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.memory.memory_stats.html)。
- `session status` 的 `since_warmup` 直接列出最近一次预热以来的增量，统计到最近完成的请求。检查 `device_alloc` 和 `device_free` 是否都为 0。单看 `torch_mib` 的净变化可能漏掉中间先释放又申请的情况。
- `--target-gib 20` 以进程总占用为参考，1 GiB 等于 1,024 MiB。启动时先建立 Kit 和 CUDA 上下文，再按可用余量预热大小两类张量缓存。空闲时仍能在 `nvidia-smi` 看见缓存。输入 `0` 可仅保留应用自身。PhysX、Warp 和 RTX 也会自行分配显存，三路录像与场景变化都会影响总量，无法固定为精确的 20 GiB。[PyTorch 缓存行为](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management)和[分配器的统计边界](https://docs.pytorch.org/docs/2.11/torch_cuda_memory.html)说明了这种差别。

## 服务器实测

**一张卡的 20 GiB 容量足以覆盖这批单环境 V5 仿真正常使用的显存。** 设置 `--target-gib 20` 后，程序会主动让大量暂时不用的 PyTorch 显存保持可复用。RTX 和 PhysX 在各自的分配器里申请场景和相机资源，不能直接把这部分 PyTorch 缓存当作空闲显存使用。进程总占用可能短暂超过目标，场景清理后会回落。参数不保证硬上限，也不独占显卡。

2026-12-28 在物理卡 0（RTX 4090，24,564 MiB）使用同一常驻进程。下表是前 40 次连续请求，包含参考采集、录像核查、抓取和现场重试。硬件和录像复核次数不计入基准分母。

| 读数 | 进程总占用 | PyTorch 保留量 |
|---|---:|---:|
| 第一次请求开始前 | 18,111 MiB | 15,834 MiB |
| 前 40 次各自结束时的范围 | 18,769–19,271 MiB | 15,834 MiB |
| 第 40 次结束时 | 18,839 MiB | 15,834 MiB |
| 上述期间按秒采到的进程高值 | 21,396 MiB | 仅在请求边界读取 |

预热后 13,242,439 次 PyTorch 张量分配均在已有池内完成。设备申请计数保持 140，释放计数保持 0，每次结束时活跃张量为 8.125 MiB，单次请求的张量峰值至多 10.134 MiB。21,396 MiB 减掉 15,834 MiB 等于 5,562 MiB，近似表示采样高点中 PyTorch 保留量以外的部分。这个差值不能直接当作关闭预热后的进程峰值，逐秒采样也可能漏掉更短的瞬时变化。

每轮关闭物理场景和录像后，进程清理仍引用旧环境的 Kit 导入缓存，在空场景上重建渲染器。下一轮在原有的稳定等待期间预热三路相机。不会清空 PyTorch 缓存。逐请求读数可用于区分两种情况，执行时增加、结束后回落属于短时需求，同类任务结束后的占用持续上升才需要排查跨轮残留。

启动会话的 SSH 已退出。重新连接可查到同一 PID，父进程为 1，无控制终端，忽略 SIGHUP。另一次断线测试在空闲约 29 分钟后仍由原进程完成 I2 的现场重试、插销和撤离，三个机位各录得 1,332 帧。这些测试证明普通断线后可以复用。进程崩溃、强制终止和服务器重启仍会丢失该进程的显存。

## 使用边界

- 每轮物理评测用新的场景、控制器和相机。单个回合内的失败重试、多目标连续交付与录像不重建世界。常驻模式沿用原计分口径。
- 同账号同物理卡只启动一个常驻会话。控制端只用账号私有目录中的 Unix 套接字，无网络端口。启动预分配前检查同卡计算进程和可用容量。启动和申请都可能遇到别的作业同时用卡。没有变更服务器的计算模式或调度配置，外部程序仍能使用剩余显存。
- 使用 `--resident` 时若会话不存在、忙碌、版本不匹配或余量不足，请检查 `session status` 和日志。不会另起一个仿真进程。重启服务器、强制结束进程或致命仿真错误可能使会话退出。
- 独立的感知评测、外部运动插件、自定义配置、需要另起 GPU 推理进程的 GraspGen 和 GraspMolmo 可继续使用原入口。复现一组对照时应记录运行方式，分别核对参考帧、轨迹和判分。
