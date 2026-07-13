import os
import shutil
import sys

def clear_directory(target_dir):
    """
    清空指定目录下的所有文件和子目录，但保留该目录本身。
    执行删除操作前需要用户确认。

    Args:
        target_dir (str): 需要清空的目标目录路径。
    """
    # 规范化路径以处理不同操作系统的路径分隔符
    target_dir = os.path.normpath(target_dir)

    print(f"准备清空目录: {target_dir}")

    # 检查目录是否存在
    if not os.path.isdir(target_dir):
        print(f"错误: 目录 '{target_dir}' 不存在。")
        sys.exit(1)

    # 要求用户确认
    prompt = f"警告: 此操作将永久删除目录 '{target_dir}' 下的所有内容。\n您确定要继续吗? (输入 'yes' 进行确认): "
    try:
        confirm = input(prompt)
    except EOFError:
        # 处理在非交互式环境中运行或输入被重定向的情况
        print("\n无法获取用户输入。为安全起见，正在中止操作。")
        sys.exit(1)

    if confirm.lower() != 'yes':
        print("操作已取消。")
        sys.exit(0)

    print(f"确认成功。开始清空目录 '{target_dir}'...")

    # 遍历目录中的所有项目
    error_occurred = False
    for filename in os.listdir(target_dir):
        file_path = os.path.join(target_dir, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
                print(f"  已删除文件: {file_path}")
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
                print(f"  已删除目录: {file_path}")
        except Exception as e:
            print(f"错误: 删除 {file_path} 时失败。原因: {e}")
            error_occurred = True

    if error_occurred:
        print(f"目录 '{target_dir}' 清空过程中发生错误。")
        sys.exit(1)
    else:
        print(f"目录 '{target_dir}' 已成功清空。")

if __name__ == '__main__':
    # 定义需要清空的目标目录
    directory_to_clear = '/root/autodl-tmp/nnime_features'
    clear_directory(directory_to_clear)