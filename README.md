# LiteLLM 网关部署说明

这份代码基于 LiteLLM 1.113.0，在官方版本上加了两项功能。

- 请求头 `x-litellm-tags` 里的 `level_one`、`level_two`、`level_three` 三种 tag 会自动从百分号编码还原成中文。
- 给某个 key 配上 Langfuse 回调后，模型调用和 agent 的工具调用都会自动上报，同一轮 agent 循环会归到同一个 trace。

部署用的文件都在 `litellm/deploy/compose/ha/`，下面的命令都在这个目录里执行。

## 启动了什么

| 服务 | 容器数 | 每个容器的 worker | 每个容器的 CPU 上限 | 每个容器的内存上限 | 在 `.env` 里对应的变量 |
|---|---|---|---|---|---|
| litellm | 2 | 2 | 3 核 | 4500M | `LITELLM_WORKERS`、`LITELLM_CPUS`、`LITELLM_MEMORY` |
| postgres | 1 | 不适用 | 2 核 | 2G | `POSTGRES_CPUS`、`POSTGRES_MEMORY` |
| redis | 1 | 不适用 | 1 核 | 1G | `REDIS_CPUS`、`REDIS_MEMORY`、`REDIS_MAXMEMORY` |
| nginx | 1 | 自动 | 不限 | 不限 | 无 |

合计 4 个网关 worker 进程，内存上限加起来 12G，按 8 核 15G 的机器配的。这些数字是上限，不是预留。

每个 litellm 实例里有 1 个主进程加上每个 worker 1 个进程，实测每个进程空闲时大约占 1.1G。所以 `LITELLM_MEMORY` 要大于 `(LITELLM_WORKERS + 1) × 1.1G`，并且留出余量。设小了内核会反复杀掉 worker，表现就是 502。

实例数固定是 2 个。要加第三个，需要在 `docker-compose.yml` 里加一个服务，并在 `nginx.conf` 的 `upstream` 里加一行。

改完 `.env` 里的这些值之后，执行 `docker compose up -d` 生效。

## 第一步 把代码放到服务器上

把整个仓库传到服务器，然后进入部署目录。

```bash
cd litellm/deploy/compose/ha
```

## 第二步 填写密钥

```bash
cp .env.example .env
chmod 600 .env
```

打开 `.env`，把空着的值填上。

全新部署时用下面的命令生成。

```bash
openssl rand -hex 16    # POSTGRES_PASSWORD 和 REDIS_PASSWORD 各生成一个
openssl rand -hex 32    # LITELLM_SALT_KEY 直接用，LITELLM_MASTER_KEY 在前面加上 sk-
openssl rand -hex 8     # UI_PASSWORD
```

接管旧部署时不要生成新的，全部沿用旧值。旧值用 `age -d .env.age` 查看。换掉 `LITELLM_SALT_KEY` 后，数据库里存的模型凭证就解不开了。

## 第三步 准备证书

已经有证书的话，把 `server.crt` 和 `server.key` 放进 `certs/` 目录。没有的话先生成一张自签证书，把 `<服务器IP>` 换成实际地址。

```bash
mkdir -p certs && chmod 700 certs
openssl req -x509 -newkey rsa:2048 -nodes -days 730 \
  -keyout certs/server.key -out certs/server.crt \
  -subj "/CN=10.74.13.111" \
  -addext "subjectAltName=IP:10.74.13.111,IP:127.0.0.1,DNS:localhost"
chmod 600 certs/server.key
```

## 第四步 接管旧部署时才需要做

全新部署跳过这一步。

1. 备份数据库。启动新版本时会自动升级表结构，这一步不容易回退。

   ```bash
   docker exec litellm-postgres pg_dump -U litellm litellm | gzip > litellm_backup_$(date +%F).sql.gz
   ```

2. 查出旧的数据库卷名，名字里带 `pgdata` 或 `postgres_data`。

   ```bash
   docker volume ls
   ```

3. 把卷名写进 `.env` 的 `POSTGRES_VOLUME`。不写的话会启动一个全新的空库，旧数据还在但是看不到。

4. 到旧的部署目录把旧服务停掉。不要加 `-v`，否则数据卷会被删掉。

   ```bash
   docker compose down
   ```

## 第五步 构建镜像

```bash
docker compose build
```

构建需要访问 ghcr、cgr.dev、GitHub、npm 和 PyPI。服务器访问不了的话，在网络通的机器上构建，再导出传到服务器。

```bash
# 在网络通的机器上
docker compose build
docker save litellm-ha:local | gzip > litellm-ha.tar.gz

# 在服务器上
docker load < litellm-ha.tar.gz
```

## 第六步 启动

```bash
docker compose up -d
docker compose ps
```

等 `litellm-1` 和 `litellm-2` 都显示 `healthy`。第一次启动要升级表结构，会慢一些。

## 第七步 检查

```bash
curl -k https://localhost:9527/health/liveliness
```

返回 `"I'm alive!"` 就是起来了。管理界面在 `https://<服务器IP>:9527/ui`，账号密码是 `.env` 里的 `UI_USERNAME` 和 `UI_PASSWORD`。

## 第八步 给 key 配置 Langfuse 回调

创建或更新 key 时，在 `metadata` 里加上 `logging`。

```bash
curl -k https://localhost:9527/key/generate \
  -H "Authorization: Bearer <LITELLM_MASTER_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "metadata": {
      "logging": [{
        "callback_name": "langfuse",
        "callback_type": "success",
        "callback_vars": {
          "langfuse_public_key": "<Langfuse 公钥>",
          "langfuse_secret_key": "<Langfuse 私钥>",
          "langfuse_host": "http://<Langfuse 地址>:3000"
        }
      }]
    }
  }'
```

之后用这个 key 发的请求会自动上报到 Langfuse，调用方不用改代码。

## 日常操作

升级代码，逐个重建，服务不中断。

```bash
docker compose build
docker compose up -d --no-deps --wait litellm-1
docker compose up -d --no-deps --wait litellm-2
docker compose exec nginx nginx -s reload
```

最后一条不能省。实例重建后 IP 可能会变，nginx 只在加载配置时解析一次地址，不重新加载就会返回 502。

改了 `ha-config.yaml` 之后，逐个重启。

```bash
docker compose restart litellm-1
docker compose restart litellm-2
```

改了 `nginx.conf` 或者换了证书之后，重新加载 nginx。

```bash
docker compose exec nginx nginx -s reload
```

看日志。

```bash
docker compose logs -f litellm-1
```

## 出现 502 Bad Gateway 怎么办

502 表示 nginx 连不上后面的 litellm 实例。按顺序检查。

1. 看两个实例的状态。

   ```bash
   docker compose ps
   ```

   显示 `health: starting` 说明还在启动，第一次启动要升级表结构，等几分钟再试。显示 `healthy` 但是仍然 502，执行第 2 步。显示 `unhealthy` 或者 `Restarting`，执行第 3 步。

2. 让 nginx 重新解析实例地址。

   ```bash
   docker compose exec nginx nginx -s reload
   ```

3. 看实例为什么起不来。

   ```bash
   docker compose logs --tail 100 litellm-1
   ```

   如果状态看起来正常但是时好时坏，检查是不是内存不够。

   ```bash
   docker inspect -f '{{.Name}} OOMKilled={{.State.OOMKilled}} 重启次数={{.RestartCount}}' litellm-1 litellm-2
   ```

   出现 `OOMKilled=true` 就把 `.env` 里的 `LITELLM_MEMORY` 调大，然后执行 `docker compose up -d`。

   接管旧数据库时最常见的原因是 `.env` 里的 `POSTGRES_PASSWORD` 和旧部署的不一样，日志里会出现 `password authentication failed`。

## 需要知道的限制

- 工具调用的耗时是网关推算的，从模型返回工具调用的时刻算到下一次请求带回工具结果的时刻。它包含网络往返和 agent 自身的处理时间，所以会比工具真实的执行时间略长。同一轮并行调用的多个工具会显示相同的耗时。同一个工具结果被重复发送时，比如重试，按第一次送达的时刻计算。
- 工具耗时依赖 Redis 在两个实例之间共享时间点，`ha-config.yaml` 里的 `cache` 配置不能去掉。记录保留 1 小时，工具执行超过 1 小时就不显示耗时。
- 工具跟踪支持 Chat Completions、Anthropic Messages 和 Responses API 三种请求格式。
- 请求头带 `x-litellm-agent-id` 时，trace 里会多一个 `invoke_agent <agent 名>` 节点，这个 agent 的模型调用和工具都挂在它下面。一条 trace 里有几个 agent 就有几个节点。同一个 agent 的两次调用如果在 1 秒内先后结束并且落在不同实例，这个节点的耗时可能少算最后一步。
- 模型调用节点的名字固定是网关侧的模型名，调用方传的 `generation_name` 不生效。
- 模型在一次回复里要了多个工具时，这些工具一起发出、一起带回，网关只知道这一批总共花了多久。它们会挂在一个 `tools ×N` 节点下面。调用方没有另外上报时间时，每个工具共用这一批的时间段。
- 调用方可以在带回工具结果的那次请求里，用请求头 `x-litellm-tool-timings`（或请求体的 `metadata.tool_timings`）传每个工具的真实耗时。内容是 JSON 数组，按执行顺序每个工具一项：`{"name": 工具名, "start": 开始毫秒, "end": 结束毫秒}`。网关按工具名对应，同名工具按顺序对应，不需要工具调用的 id。传了的工具显示真实耗时，没传或对不上的照旧由网关推算。网关只用耗时和工具之间的间隔，调用方的时钟不用和网关对齐。
- 工具是否失败是从工具发回给模型的结果里识别的，因为 Chat Completions 和 Responses API 没有表示工具失败的字段。命中下面任意一条就把工具节点标成错误并带上错误信息：Anthropic 格式的工具结果带 `is_error: true`；结果是 JSON 对象且 `success`、`ok` 为 `false`，或 `isError`、`failed` 为 `true`，或 `status` 是 `error`、`failed`，或 `error` 字段有内容；结果的任意一段文字以 `Error:`、`[ERROR]`、`Error executing`、`Error invoking`、`Exception:`、`Traceback`、`Failed to` 这类报错写法开头，或以异常类名开头。这些规则覆盖了 AgentScope 和 LangGraph 的写法。用别的方式表示失败的工具不会被标出来。
- trace 的 input 是用户在这一轮说的话，由网关从请求里取最后一条用户消息得到，调用方不用传。用户消息分成多段时，整段被一对 XML 标签包住的部分（比如 `<turn_context>...</turn_context>`）会被当成上下文去掉。完整的消息仍然在每个模型调用节点的 input 里。
- 只有 `/health/readiness`、`/openapi.json`、`/docs`、`/redoc` 这几个地址限制为服务器本机访问。
- 网络子网固定为 `172.28.0.0/24`。和服务器上别的 Docker 网络冲突时，要同时改 `docker-compose.yml` 和 `nginx.conf` 里的地址。
- Prometheus 按实例抓取 `/metrics-1` 和 `/metrics-2`，请求头要带 `Authorization: Bearer <LITELLM_MASTER_KEY>`。
