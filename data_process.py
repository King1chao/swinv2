import os
import shutil

# 原始验证集路径
val_dir = '/home/chaojin/timm_swin/tiny-imagenet-200/val'
images_dir = os.path.join(val_dir, 'images')
annotations_file = os.path.join(val_dir, 'val_annotations.txt')

# 目标文件夹（将分类好的图片保存到这里）
output_dir = os.path.join('/home/chaojin/timm_swin/tiny-imagenet-200', 'val-split')
os.makedirs(output_dir, exist_ok=True)

# 读取 annotations 文件
with open(annotations_file, 'r') as f:
    lines = f.readlines()

# 构建文件名 -> 类别的映射
file_to_class = {}
for line in lines:
    parts = line.strip().split('\t')
    file_name, class_name = parts[0], parts[1]
    file_to_class[file_name] = class_name

# 分类拷贝图片
for file_name, class_name in file_to_class.items():
    src_path = os.path.join(images_dir, file_name)
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    dst_path = os.path.join(class_dir, file_name)
    shutil.copy(src_path, dst_path)

print("验证集整理完成，结构如下：")
print(f"{output_dir}/<class_name>/*.JPEG")
