#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super().__init__()

        self.depth = 0.33
        self.width = 0.50
        self.num_classes = 1
        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]

        self.data_dir = "datasets/vehicles"
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"
        self.test_ann = "instances_test2017.json"

        self.input_size = (640, 640)
        self.test_size = (640, 640)

        self.max_epoch = 100
        self.no_aug_epochs = 10
        self.data_num_workers = 4
        self.eval_interval = 5
        self.save_history_ckpt = False

        self.mosaic_prob = 1.0
        self.mixup_prob = 0.5
        self.enable_mixup = True
        self.hsv_prob = 1.0
        self.flip_prob = 0.5

        self.basic_lr_per_img = 0.01 / 64.0
        self.test_conf = 0.01
        self.nmsthre = 0.65
