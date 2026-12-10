# SSH 远程连接指南

本文档给后续会话中的 agent 使用，目标是通过 SSH 稳定连接超算节点，并安全传输文件。当前常用节点为 `d6-hpc-debuggpu-001` 和 `d6-hpc-sjtugpu-006`。

## 背景

远程环境经过清理，原来的 `deeplearning_course_sjtu/languagemodel` 目录及其训练环境均不再保留。当前工作目录以 `~/deeplearning/DataFactory` 和 `~/deeplearning/MSASR` 为准，不要再按旧路径查找项目或环境。

SSH 配置在 Windows 用户目录中：

```text
C:\Users\18851\.ssh\config
```

由于该连接经过跳板机，普通的非交互式命令形式可能会挂起，例如：

```bash
ssh d6-hpc-debuggpu-001 hostname
ssh d6-hpc-debuggpu-001 pwd
```

更稳定的方法是使用 Windows OpenSSH 客户端打开交互式 TTY。

## 推荐连接命令

在 WSL / Codex 终端中使用：

```bash
/mnt/c/Windows/System32/cmd.exe /C "C:\Windows\System32\OpenSSH\ssh.exe -F C:\Users\18851\.ssh\config -tt -o ConnectTimeout=10 d6-hpc-debuggpu-001"
```

如果不经过 `cmd.exe /C`，也可以尝试：

```bash
/mnt/c/Windows/System32/OpenSSH/ssh.exe -F 'C:\Users\18851\.ssh\config' -tt -o ConnectTimeout=10 d6-hpc-debuggpu-001
```

但之前更稳定的是 `cmd.exe /C` 版本。

## Codex 工具调用要点

使用 `exec_command` 时需要申请网络权限，例如：

```text
cmd:
/mnt/c/Windows/System32/cmd.exe /C "C:\Windows\System32\OpenSSH\ssh.exe -F C:\Users\18851\.ssh\config -tt -o ConnectTimeout=10 d6-hpc-debuggpu-001"

tty: true
sandbox_permissions: require_escalated
```

连接刚开始时，远端/终端可能输出：

```text
\x1b[6n
```

这是一种终端光标位置查询。若连接卡在这里，向 SSH session 写入：

```text
\x1b[1;1R
```

在 Codex 中对应 `write_stdin`：

```json
{
  "session_id": <ssh_session_id>,
  "chars": "\u001b[1;1R"
}
```

## 不推荐的方式

不要优先使用 WSL 自带的：

```bash
ssh -F /mnt/c/Users/18851/.ssh/config -tt -o ConnectTimeout=10 d6-hpc-debuggpu-001
```

原因是 Windows SSH config 里的 `IdentityFile` 可能会被 WSL ssh 解析成 `/home/ming/.ssh/...`，导致找不到私钥。除非明确修正私钥路径，否则优先使用 Windows OpenSSH。

## 进入项目目录

登录后执行：

```bash
cd ~/deeplearning/DataFactory
pwd
ls -1
```

当前实际目录为：

```text
/hpc_stor03/sjtu_home/xuanming.ding/deeplearning/DataFactory
```

存储挂载方式变化时，也可能显示为：

```text
/mnt/cloudstorfs/sjtu_home/xuanming.ding/deeplearning/DataFactory
```

这两个路径指向同一套远程存储中的项目。

当前 `MSASR` 项目根目录为：

```text
/hpc_stor03/sjtu_home/xuanming.ding/deeplearning/MSASR
```

## 连接后常用检查

```bash
hostname
cd ~/deeplearning/MSASR  # 或当前任务对应的 DataFactory 子目录
pwd
git status --short --branch
ls -1
```

如果要检查 GPU：

```bash
nvidia-smi -L
```

如果任务需要 Python，先检查解释器和依赖，不要假定旧环境仍然存在：

```bash
command -v python3
python3 --version
```

注意：此前的语言模型训练环境已清理。开始任务前，应根据当前项目仓库中的说明确认所需的 Conda、容器或 Python 环境。

## 规范文件传输方式：交互式 SSH 流式上传

该跳板机允许交互式 SSH，但 SFTP、SCP、rsync 和端口转发可能不可用或不稳定。需要从本地向远端传文件时，规范方式是使用仓库中的 `ssh_tty_upload.py`：

1. 只建立一个持久化 `ssh -tt` 会话，避免逐文件重新认证。
2. 本地按 12 MiB 原始块进行 Base64 编码，通过 TTY 连续发送。
3. 远端先写 `<目标文件>.part`，绝不直接覆盖正式文件。
4. 每个文件在本地和远端计算 SHA-256；一致后才原子重命名为正式文件。
5. 重复执行时，远端正式文件若 SHA-256 已一致则输出 `SKIP`，实现文件级断点续传。
6. 连接或校验失败时保留原有正式文件；再次运行即可重试。

### 1. 准备临时 WSL SSH 配置

WSL OpenSSH 不能直接正确解析 Windows 配置里的 `~/.ssh`。把密钥复制到仅当前用户可读的临时文件：

```bash
install -m 600 \
  /mnt/c/Users/18851/.ssh/xuanming.ding-jumpserver.pem \
  /tmp/hpc-transfer-key.pem
```

创建 `/tmp/hpc-transfer-ssh-config`。以下是 `d6-hpc-sjtugpu-006` 的配置；连接其他节点时只修改 `Host`、目标 IP 和随后上传命令中的 `--host`：

```sshconfig
Host d6-hpc-sjtugpu-006
    HostName js-hpc.aispeech.com.cn
    Port 2222
    IdentityFile /tmp/hpc-transfer-key.pem
    IdentitiesOnly yes
    User xuanming.ding@xuanming.ding@10.24.18.154
    ServerAliveInterval 30
    ServerAliveCountMax 10
```

然后限制配置文件权限：

```bash
chmod 600 /tmp/hpc-transfer-ssh-config
```

不要把私钥、临时 SSH 配置或凭据提交到仓库。

### 2. 执行上传

从仓库根目录运行：

```bash
python3 ssh_tty_upload.py \
  --ssh-config /tmp/hpc-transfer-ssh-config \
  --host d6-hpc-sjtugpu-006 \
  --local-root /absolute/local/source \
  --remote-root /absolute/remote/destination \
  relative/file1 relative/directory
```

位置参数必须位于 `--local-root` 内。传入目录时脚本会递归枚举普通文件。文件很多时也可以提供 UTF-8 清单，每行一个相对路径：

```bash
python3 ssh_tty_upload.py \
  --ssh-config /tmp/hpc-transfer-ssh-config \
  --host d6-hpc-sjtugpu-006 \
  --local-root /absolute/local/source \
  --remote-root /absolute/remote/destination \
  --files-from /tmp/upload-files.txt
```

大量小文件应先打包，上传单个归档后再在远端展开，以减少逐文件校验和 shell 往返。不要为已经压缩的音频、视频或 ZIP 再做 gzip 压缩。

成功结束的判据是每个文件均出现 `OK` 或 `SKIP`，最后出现：

```text
ALL FILES VERIFIED
```

此方案是文件级续传，不是字节级续传；若单个文件传到一半时连接中断，该文件会从头重传，其余已校验文件会跳过。

### 3. 远端验收与清理

上传完成后，至少检查文件数、总大小和关键文件的 SHA-256，并确认没有残留 `.part`：

```bash
find /absolute/remote/destination -type f | wc -l
du -sh /absolute/remote/destination
find /absolute/remote/destination -type f -name '*.part' -print
sha256sum /absolute/remote/destination/path/to/key-file
```

完成后删除临时密钥和配置：

```bash
rm -f /tmp/hpc-transfer-key.pem /tmp/hpc-transfer-ssh-config
```

对仓库源码的小改动，仍应先交互式登录并检查远端 `git status`，避免覆盖未提交内容。数据集等大文件不应提交到 Git。

## 退出

任务完成后务必退出 SSH，避免 session 残留：

```bash
exit
```
