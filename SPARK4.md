# 四台 DGX Spark 的 OpenUncensored v1.8 部署

适用于四台 GB10 通过两条 RoCEv2 链路连接相邻节点的 TP4 环网。rank 0 运行前端和图像编码器。上游三机、八机与交换机方案未在本分支验证。

## 模型和权重

- 模型为 [OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/fd9ada7b1790658c30f1b930e5bcff3ca2d0a409)，固定到 `fd9ada7b1790658c30f1b930e5bcff3ca2d0a409`。API 模型名为 `DeepSeek-V4.1-Flash-1214-Uncensored`。
- Git 仅保存下载配置、[91 个文件的 SHA-256 校验值](scripts/checkpoint-uncensored.sha256)和转换脚本。权重按模型仓库的许可和访问条件获取。
- 转换前校验完整快照，包括 `edit.safetensors`。[model-view.py](scripts/model-view.py) 通过符号链接向转换器提供索引中的 48 个模型分片和必要元数据，避免把额外的编辑文件当作分片。原始目录保留给图像编码器使用。转换后的每个 rank 文件再做校验和 CRC 检查。

## 运行配置

| 项目 | 本分支配置 |
| --- | --- |
| 共享 KV 池 | `--slice 0 --kv-pool 8388608`，16 个槽位共享，单请求上下文上限 1,048,576 |
| 生成 | `MAX_TOKENS=262144`，`SLOTS=16`，`BIG_SLOTS=16`，`OEA=off` |
| 预填充 | 沿用上游 TP4 的双块预填充，每块 16,384 行，`DSGB10_PF_DMR_RSB=1` |
| 会话缓存 | `SESSION_DISK=1`，每个 rank 使用 `--session-gib 5 --disk-gib 64`，启用 `DSGB10_PF_SCRATCH=1` |
| 图像请求 | 保留上游 v1.8 调度及资源限制，前端没有额外的图片队列，`VISION_ADAPTIVE_TOKENS=0` |
| 图像特征缓存 | rank 0 使用 1,024 MiB 内存和 10 GiB SSD，编码器空闲 300 秒后卸载视觉权重 |
| 推理强度 | 如需 Max，在 Anthropic 请求中设置 `"thinking":{"type":"adaptive"}` 和 `"output_config":{"effort":"max"}` |

v1.8 按图像内容和网格计算图像哈希。命中 SSD 后，编码器按与首次编码相同的规则计算哈希，并在可用内存允许时回填内存缓存。

SSD 缓存会保留编码后的图像特征。请使用专用的私有目录，设 `VISION_SSD_GIB=0` 可关闭后续磁盘缓存。GPU 时钟属于系统设置，原部署的上限为 2,400 MHz，本分支不会调整时钟。

## 新建部署

1. 按[上游环境要求](README.md#1-prerequisites)配置 CUDA、编译工具、RDMA 和从 rank 0 到其他三个节点的 SSH。为完整模型、转换暂存文件、每个 rank 的分片和各级缓存预留足够的 NVMe 空间。
2. 在 rank 0 的仓库根目录复制模板。已有配置时先比较内容，保留自己的站点设置。

   ```bash
   cp -n scripts/local.sh.example scripts/local.sh
   cp -n ds41f-4xgx10-switchless/fleet/uncensored-v18.conf.example ~/fleet-uncensored-v18.conf
   ```

3. 编辑两个文件。将 `ring-node-*`、`192.0.2.*`、网卡和 GID 换成现场值。按物理连接顺序排列四个 rank，确保每条 NEXT 链路到下一台对应的 PREV 接口。模板默认只监听 `127.0.0.1:8888`。对外提供服务前先配置 `API_KEY_FILE` 和访问控制。
4. 在 rank 0 准备可用 GPU 的 Docker 环境。在 `scripts/local.sh` 中用 `export VISION_DOCKER_IMAGE=本地镜像名` 指定已安装的镜像，需包含兼容 GB10 的 CUDA PyTorch、Pillow、safetensors、NumPy 和 PyAV。脚本保留原部署的本地镜像标签，使用 `--pull never`，本仓库不分发该镜像。仅使用文本时可设 `VISION=0`。
5. 检查计划，然后在没有运行推理服务时准备权重。首次下载需安装 Hugging Face CLI。已有完整快照时，将 `CHECKPOINT_DIR` 指向以模型名结尾的目录，直接运行 `./scripts/prepare-weights.sh`。该脚本默认关闭下载。

   ```bash
   DRY_RUN=1 ./scripts/prepare-weights.sh
   DRY_RUN=1 ./start-switchless.sh
   AUTO_DOWNLOAD=1 ./scripts/prepare-weights.sh
   ```

6. 启动服务并核对模型。停止时运行 `./stop.sh`。

   ```bash
   ./start-switchless.sh
   ./status.sh
   curl -fsS http://127.0.0.1:8888/v1/models
   ```

### 从 v1.7 升级或回退

保留[原 v1.7 分支](https://github.com/J1ezds/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/spark4-openuncensored-v1.7)的独立工作目录和配置。在新的 v1.8 目录按上文复制模板，将旧站点的物理连接、SSH 别名和模型路径填入新配置。新版本会独立建立会话和图像缓存。两版共用四台机器，切换前请暂停请求并停止旧服务。

新安装默认使用独立的 `ds41f-1214-uncensored-v18`。原部署只读复用同一模型版本已验证的 `ds41f-1214-uncensored`。若已有这个目录且清单和模型版本匹配，将 `WEIGHTS_SUBDIR` 和四个 rank 的 `WEIGHTS`、`HASHMAP`、`ENGRAM` 中的权重子目录同时改成后者。保留 v1.8 独立的服务、程序、日志、spill 和图像缓存目录，以及两版共用的环网锁。复用模式下脚本拒绝覆盖共享分片。

[回退脚本](rollback-to-v1.7.sh) 需要本机已有独立配置、构建完毕且使用同一模型版本和环网的 v1.7 部署。运行 `./rollback-to-v1.7.sh --target /path/to/prepared-v1.7 --check` 可检查正在运行的 v1.8、旧版提交和四台机器的分片。预检会通过 SSH 访问工作节点。只有暂停客户端并确认空闲后才可用 `--apply` 代替 `--check` 切换服务。

## 离线检查

```bash
python3 -B -m unittest discover -s tests
python3 -B -m unittest discover -s ds41f-4xgx10-switchless/tools/vision -p test_vision_ssd.py
```
