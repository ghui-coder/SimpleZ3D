import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
sys.path.append('./models/backbone')
import torch.distributions as dist
import datasets.mvtec3d as mvtec3d
from datasets.mvtec3d import _CLASSNAMES as _CLASSNAMES_mvtec_3d
import datasets.mvtec as mvtec
from datasets.mvtec import _CLASSNAMES as _CLASSNAMES_mvtec_ad
import datasets.visa as visa
from datasets.visa import _CLASSNAMES as _CLASSNAMES_visa
import datasets.btad as btad
from datasets.btad import _CLASSNAMES as _CLASSNAMES_btad
import datasets.eyecandies as eyecandies
from datasets.eyecandies import _CLASSNAMES as _CLASSNAMES_eyecandies
import models.backbone.open_clip as open_clip
import models.backbone._backbones as _backbones
from models.modules._LNAMD import LNAMD
from models.modules._DNNFSM import DNNFSM
from utils.metrics import compute_metrics
from openpyxl import Workbook
from tqdm import tqdm
import pickle
import time
import cv2
import warnings
warnings.filterwarnings("ignore")
torch.set_printoptions(threshold=10000000000000000000000000000000000000000)

class SimpleZ3D():
    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.seed = seed
        self.device = torch.device("cuda:{}".format(cfg['device']) if torch.cuda.is_available() else "cpu")

        self.path = cfg['datasets']['data_path']
        self.dataset = cfg['datasets']['dataset_name']
        self.vis = cfg['testing']['vis']
        self.vis_type = cfg['testing']['vis_type']
        self.save_excel = cfg['testing']['save_excel']
        # the categories to be tested
        self.categories = cfg['datasets']['class_name']
        if isinstance(self.categories, str):
            if self.categories.lower() == 'all':
                if self.dataset == 'visa':
                    self.categories = _CLASSNAMES_visa
                elif self.dataset == 'mvtec_ad':
                    self.categories = _CLASSNAMES_mvtec_ad
                elif self.dataset == 'mvtec3d':
                    self.categories = _CLASSNAMES_mvtec_3d
                elif self.dataset == 'btad':
                    self.categories = _CLASSNAMES_btad
                elif self.dataset == 'eyecandies':
                    self.categories = _CLASSNAMES_eyecandies
            else:
                self.categories = [self.categories]

        self.model_name = cfg['models']['backbone_name']
        self.image_size = cfg['datasets']['img_resize']
        self.batch_size = cfg['models']['batch_size']
        self.pretrained = cfg['models']['pretrained']
        self.features_list = [l + 1 for l in cfg['models']['feature_layers']]
        self.divide_num = cfg['datasets']['divide_num']
        self.r_list = cfg['models']['r_list']
        self.output_dir = os.path.join(cfg['testing']['output_dir'], self.dataset, self.model_name,
                                       'imagesize{}'.format(self.image_size))
        self.alpha = cfg['DNNFSM']['alpha']
        os.makedirs(self.output_dir, exist_ok=True)

        # Depth-mask SASM parameters. The foreground mask is generated from xyz depth: foreground = z > 0.
        sasm_cfg = cfg.get('sasm', {})
        self.sasm_reference_strategy = sasm_cfg.get('reference_strategy', 'depth_mask_topk_threshold_union')
        self.sasm_cls_topk_ratio = float(sasm_cfg.get('cls_topk_ratio', 0.10))
        self.sasm_mask_topk_ratio = float(sasm_cfg.get('mask_topk_ratio', 0.10))
        self.sasm_cls_threshold = float(sasm_cfg.get('cls_threshold', 0.75))
        self.sasm_iou_threshold = float(sasm_cfg.get('iou_threshold', 0.35))
        self.sasm_min_refs = int(sasm_cfg.get('min_refs', 1))
        self.use_depth_fg_mask_for_score = bool(sasm_cfg.get('use_depth_fg_mask_for_score', False))
        self.load_backbone()

    def load_backbone(self):
        if 'dinov2' in self.model_name:
            # dino or dino_v2
            #self.dino_model = _backbones.load(self.model_name)
            if self.model_name == "dinov2_vitb14":
                local_ckpt = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov2_vitb14_pretrain.pth"
            elif self.model_name == "dinov2_vitl14":
                local_ckpt = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov2_vitl14_pretrain.pth"
            elif self.model_name == "dinov2_vits14":
                local_ckpt = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov2_vits14_pretrain.pth"
            self.dino_model = torch.hub.load(
                '/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/dinov2',
                self.model_name,
                source='local',  # 不重新下载 hubconf
                pretrained=False
            )
            # 加载本地权重
            state_dict = torch.load(local_ckpt, map_location=self.device)
            self.dino_model.load_state_dict(state_dict, strict=True)
            self.dino_model.eval()

            self.dino_model.to(self.device)
            self.preprocess = None
        elif 'dinov3' in self.model_name:
            print(self.model_name)
            REPO_DIR = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/dinov3"
            if self.model_name == "dinov3_vitl16":
                weights_path = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
            elif self.model_name == "dinov3_vitb16":
                weights_path = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
            elif self.model_name == "dinov3_vits16":
                weights_path = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
            elif self.model_name == "dinov3_vits16plus":
                weights_path = "/home/smart-solution-server-003/3D_Anomaly_Detection/SimpleZ_3DV2/checkpoints/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth"
            self.dino_model = torch.hub.load(
                REPO_DIR,
                self.model_name,
                source='local',
                weights=weights_path
            )
            self.dino_model.eval()
            self.dino_model.to(self.device)
            self.preprocess = None
        else:
            # clip
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(self.model_name,
                                                                                        self.image_size,
                                                                                        pretrained=self.pretrained)
            self.clip_model.to(self.device)

    def load_datasets(self, category, divide_num=1, divide_iter=0):
        # dataloader
        if self.dataset == 'visa':
            test_dataset = visa.VisaDataset(source=self.path, split=visa.DatasetSplit.TEST,
                                            classname=category, resize=self.image_size, imagesize=self.image_size,
                                            clip_transformer=self.preprocess,
                                            divide_num=divide_num, divide_iter=divide_iter, random_seed=self.seed)
        elif self.dataset == 'mvtec3d':
            test_dataset = mvtec3d.MVTecDataset(source=self.path, split=mvtec3d.DatasetSplit.TEST,
                                              classname=category, resize=self.image_size, imagesize=self.image_size,
                                              clip_transformer=self.preprocess,
                                              divide_num=divide_num, divide_iter=divide_iter, random_seed=self.seed)
        elif self.dataset == 'mvtec_ad':
            test_dataset = mvtec.MVTecDataset(source=self.path, split=mvtec.DatasetSplit.TEST,
                                            classname=category, resize=self.image_size, imagesize=self.image_size, clip_transformer=self.preprocess,
                                                divide_num=divide_num, divide_iter=divide_iter, random_seed=self.seed)
        elif self.dataset == 'btad':
            test_dataset = btad.BTADDataset(source=self.path, split=btad.DatasetSplit.TEST,
                                            classname=category, resize=self.image_size, imagesize=self.image_size,
                                            clip_transformer=self.preprocess,
                                            divide_num=divide_num, divide_iter=divide_iter, random_seed=self.seed)
        elif self.dataset == 'eyecandies':
            test_dataset = eyecandies.EyecandiesDataset(source=self.path, split=eyecandies.DatasetSplit.TEST,
                                            classname=category, resize=self.image_size, imagesize=self.image_size,
                                            clip_transformer=self.preprocess,
                                            divide_num=divide_num, divide_iter=divide_iter, random_seed=self.seed)
        return test_dataset

    def visualization(self, image_path_list, gt_list, pr_px, category):
        def normalization01(img):
            return (img - img.min()) / (img.max() - img.min())

        if self.vis_type == 'single_norm':
            # normalized per image
            for i, path in enumerate(image_path_list):
                anomaly_type = path.split('/')[-3]
                img_name = path.split('/')[-1]
                if anomaly_type not in ['good', 'Normal', 'ok'] and gt_list[i] != 0:
                    save_path = os.path.join(self.output_dir, category, anomaly_type)
                    os.makedirs(save_path, exist_ok=True)
                    save_path = os.path.join(save_path, img_name)
                    anomaly_map = pr_px[i].squeeze()
                    anomaly_map = normalization01(anomaly_map) * 255
                    anomaly_map = cv2.applyColorMap(anomaly_map.astype(np.uint8), cv2.COLORMAP_JET)
                    cv2.imwrite(save_path, anomaly_map)
        else:
            # normalized all image
            pr_px = normalization01(pr_px)
            for i, path in enumerate(image_path_list):
                anomaly_type = path.split('/')[-3]
                img_name = path.split('/')[-1]
                save_path = os.path.join(self.output_dir, category, anomaly_type)
                os.makedirs(save_path, exist_ok=True)
                save_path = os.path.join(save_path, img_name)
                anomaly_map = pr_px[i].squeeze()
                anomaly_map *= 255
                anomaly_map = cv2.applyColorMap(anomaly_map.astype(np.uint8), cv2.COLORMAP_JET)
                cv2.imwrite(save_path, anomaly_map)

    def make_category_data(self, category):
        print(category)
        # divide sub-datasets
        divide_num = self.divide_num
        anomaly_maps = torch.tensor([]).double()
        gt_list = []
        img_masks = []
        class_tokens = []
        image_path_list = []
        start_time_all = time.time()
        dataset_num = 0
        for divide_iter in range(divide_num):
            test_dataset = self.load_datasets(category, divide_num=divide_num, divide_iter=divide_iter)
            test_dataloader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=True,
            )

            # extract features
            patch_tokens_list_rgb = []
            patch_tokens_list_depth = []
            subset_num = len(test_dataset)
            dataset_num += subset_num
            start_time = time.time()
            for image_info in tqdm(test_dataloader):
                # for image_info in test_dataloader:
                if isinstance(image_info, dict):
                    image_depth = image_info["image_depth"].to(self.device)
                    image_rgb = image_info["image_rgb"].to(self.device)
                    image_path_list.extend(image_info["image_path_rgb"])
                    img_masks.append(image_info["mask"])
                    gt_list.extend(list(image_info["is_anomaly"].numpy()))
                with torch.no_grad(), torch.cuda.amp.autocast():
                    if self.dataset == 'mvtec3d':
                        input_image_depth = image_depth.repeat(1,3,1,1)
                    else:
                        input_image_depth = image_depth
                    input_image = image_rgb
                    if 'dinov2' in self.model_name:
                        patch_tokens_rgb = self.dino_model.get_intermediate_layers(x=input_image,n=[l - 1 for l in self.features_list],return_class_token=False)
                        # image_features_rgb = self.dino_model(input_image)
                        patch_tokens_rgb = [patch_tokens_rgb[l].cpu() for l in range(len(self.features_list))]
                        fake_cls_rgb = [torch.zeros_like(p)[:, 0:1, :] for p in patch_tokens_rgb]
                        patch_tokens_rgb = [torch.cat([fake_cls_rgb[i], patch_tokens_rgb[i]], dim=1) for i in
                                        range(len(patch_tokens_rgb))]

                        patch_tokens_depth = self.dino_model.get_intermediate_layers(x=input_image_depth,n=[l - 1 for l in self.features_list],
                                                                               )
                        patch_tokens_depth = [patch_tokens_depth[l].cpu() for l in range(len(self.features_list))]
                        fake_cls_depth = [torch.zeros_like(p)[:, 0:1, :] for p in patch_tokens_depth]
                        patch_tokens_depth = [torch.cat([fake_cls_depth[i], patch_tokens_depth[i]], dim=1) for i in
                                        range(len(patch_tokens_depth))]
                    elif 'dino' in self.model_name:
                        patch_tokens_all = self.dino_model.get_intermediate_layers(x=input_image,
                                                                                   n=max(self.features_list))
                        image_features = self.dino_model(input_image)
                        patch_tokens = [patch_tokens_all[l - 1].cpu() for l in self.features_list]
                    else:  # clip
                        image_features, patch_tokens_rgb = self.clip_model.encode_image(input_image, self.features_list)
                        patch_tokens_rgb = [patch_tokens_rgb[l].cpu() for l in range(len(self.features_list))]
                        _, patch_tokens_depth = self.clip_model.encode_image(input_image_depth, self.features_list)
                        patch_tokens_depth = [patch_tokens_depth[l].cpu() for l in range(len(self.features_list))]
                patch_tokens_list_rgb.append(patch_tokens_rgb)  # (B, L+1, C)
                patch_tokens_list_depth.append(patch_tokens_depth)  # (B, L+1, C)

            end_time = time.time()
            print('extract time: {}ms per image'.format((end_time - start_time) * 1000 / subset_num))

            # LNAMD
            feature_dim = patch_tokens_list_rgb[0][0].shape[-1]
            anomaly_maps_r = torch.tensor([]).double()
            for r in self.r_list:
                start_time = time.time()
                print('aggregation degree: {}'.format(r))
                LNAMD_r = LNAMD(device=self.device, r=r, feature_dim=feature_dim, feature_layer=self.features_list)
                Z_layers_rgb = {}
                Z_layers_depth = {}
                for im in range(len(patch_tokens_list_rgb)):
                    patch_tokens_rgb = [p.to(self.device) for p in patch_tokens_list_rgb[im]]
                    with torch.no_grad(), torch.cuda.amp.autocast():
                        features_rgb = LNAMD_r._embed(patch_tokens_rgb)
                        features_rgb /= features_rgb.norm(dim=-1, keepdim=True)
                        for l in range(len(self.features_list)):
                            # save the aggregated features
                            if str(l) not in Z_layers_rgb.keys():
                                Z_layers_rgb[str(l)] = []
                            Z_layers_rgb[str(l)].append(features_rgb[:, :, l, :])

                for im in range(len(patch_tokens_list_depth)):
                    patch_tokens_depth = [p.to(self.device) for p in patch_tokens_list_depth[im]]
                    with torch.no_grad(), torch.cuda.amp.autocast():
                        features_depth = LNAMD_r._embed(patch_tokens_depth)
                        features_depth /= features_depth.norm(dim=-1, keepdim=True)
                        for l in range(len(self.features_list)):
                            # save the aggregated features
                            if str(l) not in Z_layers_depth.keys():
                                Z_layers_depth[str(l)] = []
                            Z_layers_depth[str(l)].append(features_depth[:, :, l, :])
                end_time = time.time()
                print('LNAMD-{}: {}ms per image'.format(r, (end_time - start_time) * 1000 / subset_num))

                #DNNFSM
                anomaly_maps_l = torch.tensor([]).double()
                start_time = time.time()
                for l in Z_layers_rgb.keys():
                    # different layers
                    Z_rgb = torch.cat(Z_layers_rgb[l], dim=0).to(self.device)  # (N, L, C)
                    Z_depth = torch.cat(Z_layers_depth[l], dim=0).to(self.device)  # (N, L, C)

                    print('layer-{} mutual scoring...'.format(l))
                    anomaly_maps_rgb = DNNFSM(Z=Z_rgb, alpha=self.alpha, device=self.device)
                    anomaly_maps_depth = DNNFSM(Z=Z_depth, alpha=self.alpha,device=self.device)
                    anomaly_maps_mm = anomaly_maps_rgb + anomaly_maps_depth
                    anomaly_maps_l = torch.cat((anomaly_maps_l, anomaly_maps_mm.unsqueeze(0).cpu()), dim=0)
                    torch.cuda.empty_cache()
                anomaly_maps_l = torch.mean(anomaly_maps_l, 0)
                anomaly_maps_r = torch.cat((anomaly_maps_r, anomaly_maps_l.unsqueeze(0)), dim=0)
                end_time = time.time()
                print('DNNFSM: {}ms per image'.format((end_time - start_time) * 1000 / subset_num))
            anomaly_maps_iter = torch.mean(anomaly_maps_r, 0).to(self.device)
            del anomaly_maps_r
            torch.cuda.empty_cache()

            # interpolate
            B, L = anomaly_maps_iter.shape
            H = int(np.sqrt(L))
            anomaly_maps_iter = F.interpolate(anomaly_maps_iter.view(B, 1, H, H),size=self.image_size, mode='bilinear', align_corners=True)
            anomaly_maps = torch.cat((anomaly_maps, anomaly_maps_iter.cpu()), dim=0)
        end_time_all = time.time()
        print('SimpleZ3D: {}ms per image'.format((end_time_all - start_time_all) * 1000 / dataset_num))
        anomaly_maps = anomaly_maps.cpu().numpy()
        torch.cuda.empty_cache()
        B = anomaly_maps.shape[0]  # the number of unlabeled test images
        ac_score = np.array(anomaly_maps).reshape(B, -1).max(-1)
        print('computing metrics...')
        pr_sp = np.array(ac_score)
        gt_sp = np.array(gt_list)
        gt_px = torch.cat(img_masks, dim=0).numpy().astype(np.int32)
        pr_px = np.array(anomaly_maps)
        image_metric, pixel_metric = compute_metrics(gt_sp, pr_sp, gt_px, pr_px)
        auroc_sp, f1_sp, ap_sp = image_metric
        auroc_px, f1_px, ap_px, aupro = pixel_metric
        print(category)
        print('image-level, auroc:{}, f1:{}, ap:{}'.format(auroc_sp * 100, f1_sp * 100, ap_sp * 100))
        print('pixel-level, auroc:{}, f1:{}, ap:{}, aupro:{}'.format(auroc_px * 100, f1_px * 100, ap_px * 100,
                                                                     aupro * 100))

        if self.vis:
            print('visualization...')
            self.visualization(image_path_list, gt_list, pr_px, category)

        return image_metric, pixel_metric

    def main(self):
        auroc_sp_ls = []
        f1_sp_ls = []
        ap_sp_ls = []
        auroc_px_ls = []
        f1_px_ls = []
        ap_px_ls = []
        aupro_ls = []
        for category in self.categories:
            image_metric, pixel_metric = self.make_category_data(category=category, )
            auroc_sp, f1_sp, ap_sp = image_metric
            auroc_px, f1_px, ap_px, aupro = pixel_metric
            auroc_sp_ls.append(auroc_sp)
            f1_sp_ls.append(f1_sp)
            ap_sp_ls.append(ap_sp)
            auroc_px_ls.append(auroc_px)
            f1_px_ls.append(f1_px)
            ap_px_ls.append(ap_px)
            aupro_ls.append(aupro)
        # mean
        auroc_sp_mean = sum(auroc_sp_ls) / len(auroc_sp_ls)
        f1_sp_mean = sum(f1_sp_ls) / len(f1_sp_ls)
        ap_sp_mean = sum(ap_sp_ls) / len(ap_sp_ls)
        auroc_px_mean = sum(auroc_px_ls) / len(auroc_px_ls)
        f1_px_mean = sum(f1_px_ls) / len(f1_px_ls)
        ap_px_mean = sum(ap_px_ls) / len(ap_px_ls)
        aupro_mean = sum(aupro_ls) / len(aupro_ls)

        for i, category in enumerate(self.categories):
            print(category)
            print('image-level, auroc:{}, f1:{}, ap:{}'.format(auroc_sp_ls[i] * 100, f1_sp_ls[i] * 100,
                                                               ap_sp_ls[i] * 100))
            print('pixel-level, auroc:{}, f1:{}, ap:{}, aupro:{}'.format(auroc_px_ls[i] * 100, f1_px_ls[i] * 100,
                                                                         ap_px_ls[i] * 100, aupro_ls[i] * 100))
        print('mean')
        print('image-level, auroc:{}, f1:{}, ap:{}'.format(auroc_sp_mean * 100, f1_sp_mean * 100, ap_sp_mean * 100))
        print('pixel-level, auroc:{}, f1:{}, ap:{}, aupro:{}'.format(auroc_px_mean * 100, f1_px_mean * 100,
                                                                     ap_px_mean * 100, aupro_mean * 100))

        # save in excel
        if self.save_excel:
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "SimpleZ3D_results"
            sheet.cell(row=1, column=2, value='auroc_px')
            sheet.cell(row=1, column=3, value='f1_px')
            sheet.cell(row=1, column=4, value='ap_px')
            sheet.cell(row=1, column=5, value='aupro')
            sheet.cell(row=1, column=6, value='auroc_sp')
            sheet.cell(row=1, column=7, value='f1_sp')
            sheet.cell(row=1, column=8, value='ap_sp')
            for col_index in range(2):
                for row_index in range(len(self.categories)):
                    if col_index == 0:
                        sheet.cell(row=row_index + 2, column=col_index + 1, value=self.categories[row_index])
                    else:
                        sheet.cell(row=row_index + 2, column=col_index + 1, value=auroc_px_ls[row_index] * 100)
                        sheet.cell(row=row_index + 2, column=col_index + 2, value=f1_px_ls[row_index] * 100)
                        sheet.cell(row=row_index + 2, column=col_index + 3, value=ap_px_ls[row_index] * 100)
                        sheet.cell(row=row_index + 2, column=col_index + 4, value=aupro_ls[row_index] * 100)
                        sheet.cell(row=row_index + 2, column=col_index + 5, value=auroc_sp_ls[row_index] * 100)
                        sheet.cell(row=row_index + 2, column=col_index + 6, value=f1_sp_ls[row_index] * 100)
                        sheet.cell(row=row_index + 2, column=col_index + 7, value=ap_sp_ls[row_index] * 100)
                    if row_index == len(self.categories) - 1:
                        if col_index == 0:
                            sheet.cell(row=row_index + 3, column=col_index + 1, value='mean')
                        else:
                            sheet.cell(row=row_index + 3, column=col_index + 1, value=auroc_px_mean * 100)
                            sheet.cell(row=row_index + 3, column=col_index + 2, value=f1_px_mean * 100)
                            sheet.cell(row=row_index + 3, column=col_index + 3, value=ap_px_mean * 100)
                            sheet.cell(row=row_index + 3, column=col_index + 4, value=aupro_mean * 100)
                            sheet.cell(row=row_index + 3, column=col_index + 5, value=auroc_sp_mean * 100)
                            sheet.cell(row=row_index + 3, column=col_index + 6, value=f1_sp_mean * 100)
                            sheet.cell(row=row_index + 3, column=col_index + 7, value=ap_sp_mean * 100)
            workbook.save(os.path.join(self.output_dir, 'results.xlsx'))

