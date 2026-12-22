# HY4 TP8 + DFly5 实验

仅在 xiabo_vllm_1221 的 gfx938 64CU 环境验证。使用与此分支匹配的已安装插件。
在 Linux 仓库根目录执行以下命令，先确认 0–7 卡及本地端口 29339 空闲。
补丁只应用于临时目录，会将副本的图模式限定为 DFly5。

```bash
set -eu
lock="$PWD/experiments/hy4_tp8/run_tp8.lock"
w=$(mktemp -d /opt/hy4-dfly.XXXXXX)
cp -a experiments/hy4_tp8/. "$w/"
cp -a /usr/local/lib/python3.12/site-packages/hcu_vllm_das "$w/"
cd "$w"
patch -F0 -p1 < dfly/dfly.patch
flock -n -E 75 "$lock" bash cudagraph/serve_tp8_cudagraph.sh
```

主模型 FULL_DECODE_ONLY，草稿模型 eager，每次提议 5 个 token。
每条序列验证 6 个 token，因此 1、2、4、8 并发对应 6、12、24、48 四档。
日志中四档均观察到 FULL。logits 配置上限保持 128 MB。

使用 temperature=0、max_tokens=64，提示词为“从 N 开始连续列举一百个自然数，用逗号分隔。”
依次测试 N=1、1–8、11–12、11–14，每组同时发送。
15 条输出均符合预期数字序列前缀。/metrics 中 accepted tokens 增加 838，draft tokens 增加 890。
该测试仅验证短文本功能，未比较吞吐或精度。服务退出时有 nanobind 引用泄漏告警。
