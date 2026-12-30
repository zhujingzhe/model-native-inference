import os
from huggingface_hub import snapshot_download

def download_model():
    # 1. 设置 Hugging Face 镜像站地址
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    # 2. 配置模型信息（修改为你的绝对路径）
    repo_id = "Qwen/Qwen2.5-8B"  # 模型在 HF 上的 ID
    local_dir = "/data1/workspace/jingzhe/models/Qwen2.5-8B"  # 绝对路径，直接指定目标文件夹

    print(f"准备从镜像站下载模型: {repo_id}")
    print(f"保存路径: {os.path.abspath(local_dir)}")  # 验证绝对路径是否正确
    print("开始下载... (支持断点续传，如果中断请重新运行)")

    try:
        # 3. 开始下载
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
            # token="你的_HuggingFace_Token"  # 公开模型无需填写
        )
        print("\n下载完成！")
        print(f"模型已保存在: {local_dir}")

    except Exception as e:
        print(f"\n下载过程中发生错误: {e}")
        print("请检查：1. 网络连接 2. 磁盘空间（至少预留 15GB）3. 路径权限是否足够")

if __name__ == "__main__":
    download_model()
