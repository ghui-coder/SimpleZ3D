import os
from enum import Enum
import PIL
import cv2
import numpy as np
import torch
from torchvision import transforms
import random
from utils.mvtec3d_utils import *  # 保留原工具函数，但深度图读取将重写
from utils.general_utils import SquarePad
from scipy import ndimage

# Eyecandies的10个类别
_CLASSNAMES = [
    "CandyCane", "ChocolateCookie", "ChocolatePraline", "Confetto",
    "GummyBear", "HazelnutTruffle", "LicoriceSandwich", "Lollipop",
    "Marshmallow", "PeppermintCandy"
]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


def fill_depth_map(depth_image, iterations=2):
    """填充深度图中的缺失值（值为0的区域），与MVTec代码保持一致"""
    dimg = depth_image
    for i in range(iterations):
        zero_mask = np.where(dimg == 0, np.ones_like(dimg), np.zeros_like(dimg))
        dimg_tensor = torch.from_numpy(dimg)
        h, w = dimg_tensor.shape
        dimg_tensor = dimg_tensor.reshape((1, 1, h, w))
        dimg_t = torch.nn.functional.unfold(dimg_tensor, 3, dilation=1, padding=1, stride=1)
        dimg_t_nonzero_sum = torch.sum(torch.where(dimg_t > 0, torch.ones_like(dimg_t), torch.zeros_like(dimg_t)),
                                       dim=1,
                                       keepdim=True)
        dimg_t_sum = torch.sum(dimg_t, dim=1, keepdim=True)
        dimg_t_filtered = dimg_t_sum / (dimg_t_nonzero_sum + 1e-12)
        dimg_out = torch.nn.functional.fold(dimg_t_filtered, dimg.shape[:2], 1, dilation=1, padding=0, stride=1)
        dimg = dimg_out.numpy()[0, 0, :, :] * zero_mask + (1.0 - zero_mask) * dimg
    return dimg


class EyecandiesDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            source,
            classname,
            resize=256,
            imagesize=224,
            split=DatasetSplit.TRAIN,
            clip_transformer=None,
            k_shot=0,
            random_seed=42,
            divide_num=1,
            divide_iter=0,
            **kwargs,
    ):
        super().__init__()
        self.resize = resize
        self.source = source
        self.split = split
        self.classnames_to_use = [classname] if classname is not None else _CLASSNAMES

        self.imgpaths_per_class_depth, self.imgpaths_per_class_rgb, self.data_to_iterate = self.get_image_data()
        if divide_num > 1:
            self.data_to_iterate = self.sub_datasets(self.data_to_iterate, divide_num, divide_iter, random_seed)

        if k_shot > 0:
            torch.manual_seed(random_seed)
            if k_shot >= len(self.data_to_iterate):
                pass
            else:
                indices = torch.randint(0, len(self.data_to_iterate), (k_shot,))
                self.data_to_iterate = [self.data_to_iterate[i] for i in indices]

        if clip_transformer is None:
            self.transform_img = [
                transforms.Resize((resize, resize)),
                transforms.CenterCrop(imagesize),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
            self.transform_img = transforms.Compose(self.transform_img)
        else:
            self.transform_img = clip_transformer

        self.transform_mask = [
            transforms.Resize((resize, resize)),
            transforms.CenterCrop(imagesize),
            transforms.ToTensor(),
        ]
        self.transform_mask = transforms.Compose(self.transform_mask)
        self.imagesize = (3, imagesize, imagesize)

    def sub_datasets(self, full_datasets, divide_num, divide_iter, random_seed=42):
        """数据子集划分逻辑，与MVTec代码一致"""
        if divide_num == 0:
            return full_datasets
        random.seed(random_seed)
        id_dict = {}
        for i in range(len(full_datasets)):
            anomaly_type = full_datasets[i][2].split('/')[-2]
            if anomaly_type not in id_dict.keys():
                id_dict[anomaly_type] = []
            id_dict[anomaly_type].append(i)
        sub_id_list = []
        for k in id_dict.keys():
            type_id_list = id_dict[k]
            random.shuffle(type_id_list)
            devide_list = [type_id_list[i:i + divide_num] for i in range(0, len(type_id_list), divide_num)]
            sub_list = [devide_list[i][divide_iter] for i in range(len(devide_list)) if
                        len(devide_list[i]) > divide_iter]
            sub_id_list.extend(sub_list)
        return [full_datasets[id] for id in sub_id_list]

    def __getitem__(self, idx):
        """返回数据项，结构与MVTec一致但适配Eyecandies的深度图格式"""
        classname, anomaly, image_path_depth, image_path_rgb, mask_path = self.data_to_iterate[idx]
        # RGB图像处理（不变）
        image_rgb = PIL.Image.open(image_path_rgb).convert("RGB")
        image_rgb = self.transform_img(image_rgb)  # (3, imagesize, imagesize)

        # 深度图处理：Eyecandies使用PNG格式，直接读取为单通道深度值
        depth_image = cv2.imread(image_path_depth, cv2.IMREAD_UNCHANGED)  # 读取PNG深度图（16位或单通道）
        depth_image = depth_image.astype(np.float32)
        depth_image = cv2.resize(depth_image, (self.resize, self.resize), interpolation=cv2.INTER_NEAREST)

        zero_mask = np.where(depth_image == 0, np.ones_like(depth_image), np.zeros_like(depth_image))
        im_min = np.min(depth_image * (1.0 - zero_mask) + 1000 * zero_mask)
        im_max = np.max(depth_image)
        image = (depth_image - im_min) / (im_max - im_min)
        image = image * 0.8 + 0.1
        image = image * (1.0 - zero_mask)  # 0 are missing pixels, the rest are in [0.1,0.9]
        image = fill_depth_map(image)  # fill missing pixels with mean of local valid values
        image = np.expand_dims(image, 2)
        image = np.transpose(image, (2, 0, 1))
        image_depth = torch.from_numpy(image)

        #
        depth_np = image_depth.squeeze().cpu().numpy()
        # 归一化到0-255
        depth_norm = cv2.normalize(depth_np, None, 0, 255, cv2.NORM_MINMAX)
        depth_uint8 = depth_norm.astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_uint8,cv2.COLORMAP_JET)  # COLORMAP_JET，COLORMAP_HOT，COLORMAP_INFERNO，COLORMAP_PLASMA
        depth_color_rgb = cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB)
        depth_color_pil = PIL.Image.fromarray(depth_color_rgb)
        image_depth = self.transform_img(depth_color_pil)

        if self.split == DatasetSplit.TEST and mask_path is not None:
            mask = PIL.Image.open(mask_path)
            mask = self.transform_mask(mask)
        else:
            mask = torch.zeros((1, self.imagesize[1], self.imagesize[2]))  # 注意：imagesize是(3,H,W)，掩码取H,W

        return {
            "image_depth": image_depth,  # 形状 (1, H, W)
            "image_rgb": image_rgb,  # 形状 (3, H, W)
            "mask": mask,  # 形状 (1, H, W)
            "is_anomaly": int(anomaly != "good"),
            "image_path_depth": image_path_depth,  # 修改键名以反映深度图路径
            "image_path_rgb": image_path_rgb
        }

    def __len__(self):
        return len(self.data_to_iterate)

    def get_image_data(self):
        """构建数据路径列表，适配Eyecandies的目录结构"""
        imgpaths_per_class_depth = {}
        imgpaths_per_class_rgb = {}
        maskpaths_per_class = {}

        for classname in self.classnames_to_use:
            classpath = os.path.join(self.source, classname, self.split.value)
            maskpath = os.path.join(self.source, classname, self.split.value)
            anomaly_types = os.listdir(classpath)
            imgpaths_per_class_depth[classname] = {}
            imgpaths_per_class_rgb[classname] = {}
            maskpaths_per_class[classname] = {}

            for anomaly in anomaly_types:
                # Eyecandies的深度图在"depth"文件夹，格式为PNG
                anomaly_path_depth = os.path.join(classpath, anomaly, "depth")
                anomaly_files_depth = sorted(os.listdir(anomaly_path_depth))

                anomaly_path_rgb = os.path.join(classpath, anomaly, "rgb")
                anomaly_files_rgb = sorted(os.listdir(anomaly_path_rgb))

                imgpaths_per_class_depth[classname][anomaly] = [
                    os.path.join(anomaly_path_depth, x) for x in anomaly_files_depth
                ]
                imgpaths_per_class_rgb[classname][anomaly] = [
                    os.path.join(anomaly_path_rgb, x) for x in anomaly_files_rgb
                ]

                if self.split == DatasetSplit.TEST and anomaly != "good":
                    anomaly_mask_path = os.path.join(maskpath, anomaly, "gt")
                    anomaly_mask_files = sorted(os.listdir(anomaly_mask_path))
                    maskpaths_per_class[classname][anomaly] = [
                        os.path.join(anomaly_mask_path, x) for x in anomaly_mask_files
                    ]
                else:
                    maskpaths_per_class[classname]["good"] = None

        # 构建数据列表，确保RGB和深度图路径正确关联
        data_to_iterate = []
        for classname in sorted(imgpaths_per_class_depth.keys()):
            for anomaly in sorted(imgpaths_per_class_depth[classname].keys()):
                for i, image_path_depth in enumerate(imgpaths_per_class_depth[classname][anomaly]):
                    # 根据深度图路径生成对应的RGB路径：深度图名为"x_depth.png"，RGB图为"x.png"
                    base_name = os.path.basename(image_path_depth).replace("_depth.png", ".png")
                    image_path_rgb = image_path_depth.replace("/depth/", "/rgb/").replace("_depth.png", ".png")

                    # 验证路径是否存在
                    if not os.path.exists(image_path_rgb):
                        raise FileNotFoundError(f"RGB图像路径不存在: {image_path_rgb}")

                    data_tuple = [classname, anomaly, image_path_depth, image_path_rgb]
                    if self.split == DatasetSplit.TEST and anomaly != "good":
                        # 掩码路径假设与MVTec相同（在gt文件夹）
                        mask_name = base_name  # 掩码文件名与RGB图像相同
                        mask_path = os.path.join(
                            self.source, classname, self.split.value, anomaly, "gt", mask_name
                        )
                        if os.path.exists(mask_path):
                            data_tuple.append(mask_path)
                        else:
                            data_tuple.append(None)  # 掩码可能不存在
                    else:
                        data_tuple.append(None)
                    data_to_iterate.append(data_tuple)

        return imgpaths_per_class_depth, imgpaths_per_class_rgb, data_to_iterate