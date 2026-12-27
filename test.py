# """General-purpose test script for image-to-image translation.
#
# Once you have trained your model with train.py, you can use this script to test the model.
# It will load a saved model from '--checkpoints_dir' and save the results to '--results_dir'.
#
# It first creates model and dataset given the option. It will hard-code some parameters.
# It then runs inference for '--num_test' images and save results to an HTML file.
#
# Example (You need to train models first or download pre-trained models from our website):
#     Test a CycleGAN model (both sides):
#         python test.py --dataroot ./datasets/maps --name maps_cyclegan --model cycle_gan
#
#     Test a CycleGAN model (one side only):
#         python test.py --dataroot datasets/horse2zebra/testA --name horse2zebra_pretrained --model test --no_dropout
#
#     The option '--model test' is used for generating CycleGAN results only for one side.
#     This option will automatically set '--dataset_mode single', which only loads the images from one set.
#     On the contrary, using '--model cycle_gan' requires loading and generating results in both directions,
#     which is sometimes unnecessary. The results will be saved at ./results/.
#     Use '--results_dir <directory_path_to_save_result>' to specify the results directory.
#
#     Test a pix2pix model:
#         python test.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --direction BtoA
#
# See options/base_options.py and options/test_options.py for more test options.
# See training and test tips at: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/docs/tips.md
# See frequently asked questions at: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/docs/qa.md
# """
# import os
# from options.test_options import TestOptions
# from data import create_dataset
# from models import create_model
# from util.visualizer import save_images
# from util import html
# import numpy as np
# from skimage.metrics import peak_signal_noise_ratio, structural_similarity
# import torch
# import cv2
# import re
#
# # try:
# #     import wandb
# # except ImportError:
# #     print('Warning: wandb package cannot be found. The option "--use_wandb" will result in error.')
# def check_img_data_range(img):
#     if img.dtype == np.uint8:
#         return 255
#     else:
#         return 1.0
#
# def cal_psnr(img1, img2):
#     if type(img1) == torch.Tensor:
#         img1 = img1.cpu().data.numpy()
#     if type(img2) == torch.Tensor:
#         img2 = img2.cpu().data.numpy()
#     mse = np.mean((img1 / 255. - img2 / 255.) ** 2)
#     if mse < 1.0e-10:
#         return 100
#     return peak_signal_noise_ratio(img1, img2, data_range=check_img_data_range(img1))
#
# def cal_ssim(img1, img2):
#     return structural_similarity(img1, img2, multichannel=(len(img1.shape) == 3),
#                                  data_range=check_img_data_range(img1), channel_axis=-1)
#
#
#
# # cyclegan_test
# # python test.py  --dataroot /home/ling/1229/fm/DataSet_KAIST/ --model test --name KAIST_cyclegan --no_dropout --which_epoch 1
# # python test.py  --dataroot D:/WorkSpace/Code/dataset1 --model test --name IRVI_cyclegan --no_dropout --which_epoch 1
#
# # pix2pix_test
# # python test.py  --dataroot D:/WorkSpace/Code/dataset1 --name KAIST_pix2pix --direction BtoA --model pix2pix --which_epoch 1
# # python test.py  --dataroot D:/WorkSpace/Code/dataset1 --name IRVI_pix2pix --direction BtoA --model pix2pix --which_epoch 1
# if __name__ == '__main__':
#     opt = TestOptions().parse()  # get test options
#     # hard-code some parameters for test
#     opt.num_threads = 0   # test code only supports num_threads = 0
#     opt.batch_size = 1    # test code only supports batch_size = 1
#     opt.serial_batches = True  # disable data shuffling; comment this line if results on randomly chosen images are needed.
#     opt.no_flip = True    # no flip; comment this line if results on flipped images are needed.
#     opt.display_id = -1   # no visdom display; the test code saves the results to a HTML file.
#     opt.dataset_mode = 'aligned'
#     dataset = create_dataset(opt, 'test')  # create a dataset given opt.dataset_mode and other options
#     dataset_size_test = len(dataset)  # get the number of images in the dataset.
#     print('The number of testing images = %d' % dataset_size_test)
#     model = create_model(opt)      # create a model given opt.model and other options
#     model.setup(opt)               # regular setup: load and print networks; create schedulers
#
#     path = '/home/image1325_user/disk6/wangxuyang_24/datasets/P2P'
#
#     # initialize logger
#     # if opt.use_wandb:
#     #     wandb_run = wandb.init(project=opt.wandb_project_name, name=opt.name, config=opt) if not wandb.run else wandb.run
#     #     wandb_run._label(repo='CycleGAN-and-pix2pix')
#     # cur_path = os.path.abspath('../Test/')
#     # cur_path = '/media/ling/软件安装/1229/fm_ftgan/Test'
#     # test_filepath = 'test_cyclegan_' + str(opt.which_epoch)  #
#     # test_filepath = 'test_cyclegan_' + str(opt.which_epoch)  #
#     # model_test_result_path = os.path.join(cur_path, test_filepath)
#     # if os.path.exists(model_test_result_path) is not True:
#     #     os.makedirs(model_test_result_path)
#     # Test_save_img_path = os.path.join(model_test_result_path, 'test_img_10')
#     # if os.path.exists(Test_save_img_path) is not True:
#     #     os.makedirs(Test_save_img_path)
#
#     if opt.eval:
#         model.eval()
#     img_num = 0
#     ssim_test_sum = 0
#     psnr_test_sum = 0
#     message_test_epoch = ''
#     for i, data in enumerate(dataset):
#         # if i >= opt.num_test:  # only apply our model to opt.num_test images.
#         #     break
#         img_num = img_num + 1
#         model.set_input(data)  # unpack data from data loader
#         model.test()           # run inference
#         visuals = model.get_current_visuals()  # get image results
#         # img_path = model.get_image_paths()     # get image paths
#
#         tir = visuals['real_A']
#         fake = visuals['fake_B']
#         label = visuals['real_B']
#         tir = ((tir + 1) / 2)*255
#         fake = ((fake + 1) / 2)*255
#         label = ((label + 1) / 2)*255
#
#         tirs = np.clip(tir.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
#         result = np.clip(fake.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
#         labels = np.clip(label.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
#
#         ssim_test = cal_ssim(labels, result)
#         psnr_test = cal_psnr(labels, result)
#         ssim_test_sum = ssim_test_sum + ssim_test
#         psnr_test_sum = psnr_test_sum + psnr_test
#
#         # if ((i + 1) % 1000 == 0):
#         if ((i + 1) % 1 == 0):
#             # color_img_sum = np.hstack([tirs, result, labels])
#             # color_img_sum = cv2.cvtColor(color_img_sum, cv2.COLOR_BGR2RGB)  # 将BGR转换成RGB
#
#             # cv2.imwrite(Test_save_img_path + '/test_' + str(opt.which_epoch) + '_' + str(i + 1) + "_tir.png", tirs)
#             result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
#             Apath = str(data['A_paths'])
#             imgpath = ''.join(re.findall(r'\d+', Apath))
#             writePath = path + '/' + imgpath + ".png"
#             cv2.imwrite(writePath, result)
#
#
#             # 直接用循环的序号 i+1 来命名
#             # writePath = path + '/' + str(i + 1) + ".png"
#             #
#             # cv2.imwrite(writePath, result)
#             # cv2.imwrite(path + '/' + str(i) + "lab.png", labels)
#             # cv2.imwrite(Test_save_img_path + '/test_' + str(opt.which_epoch) + '_' + str(i + 1) + "_rgb.png", labels)
#
#             message = '(epoch: %d, iters: %d, test_ssim: %.5f,test_psnr:%.5f) ' % (
#                 1, img_num, ssim_test_sum/img_num, psnr_test_sum/img_num)
#             message_test_epoch = message_test_epoch + '\n' + message
#             print(message)
#
#     ssim_test_avg = ssim_test_sum / img_num
#     psnr_test_avg = psnr_test_sum / img_num
#     message1 = 'TestSSIM: %.5f\nTestPSNR:%.5f ' % (ssim_test_avg, psnr_test_avg)
#     print('\n' + message1)
#
#     #     if i % 5 == 0:  # save images to an HTML file
#     #         print('processing (%04d)-th image... %s' % (i, img_path))
#     #     save_images(webpage, visuals, img_path, aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)
#     # webpage.save()  # save the HTML
import os
from options.test_options import TestOptions
from data import CreateDataLoader
from models import create_model
from util.visualizer import save_images
from util import html
import csv

import cv2
import numpy as np
from tqdm import tqdm

from data import CreateDataLoader
from models import create_model
from options.test_options import TestOptions


if __name__ == '__main__':
    opt = TestOptions().parse()
    opt.nThreads = 1  # test code only supports nThreads = 1
    opt.batchSize = 1  # test code only supports batchSize = 1
    opt.serial_batches = True  # no shuffle
    opt.no_flip = True  # no flip
    opt.display_id = -1  # no visdom display
    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    model = create_model(opt)
    print(model.get_image_paths)
    model.setup(opt)
    ssim_test_sum = 0
    psnr_test_sum = 0
    img_test_num = 0
    # create website
    # web_dir = os.path.join(opt.results_dir, opt.name, '%s_%s' % (opt.phase, opt.which_epoch))
    # webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.which_epoch))

    with tqdm(total=len(dataset), ascii=True) as tt2:
        tt2.set_description('cal Test')
        for i, data in enumerate(dataset):
            # if i >= opt.how_many:
            #     break
            img_test_num = img_test_num + 1
            model.set_input(data)
            model.test()#  在test函数中有forward函数，在pix2pix_model文件中实现了对forward函数的重写  def forward(self): self.fake_B = self.netG(self.real_A)

            # visuals = model.get_current_visuals()#方法返回 visual_ret 字典，这个字典包含了当前模型的所有视觉输出 包括['real_A', 'fake_B', 'real_B']
            # img_path = model.get_image_paths()
            #
            # print('processing (%04d)-th image... %s' % (i, img_path))
            # save_images(webpage, visuals, img_path, aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)

            fake = model.get_img_gen(data)
            # result=trans(fake.cpu().data.numpy())
            result = np.clip(fake.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)  # fake B



            label = model.get_img_label(data)  # real B
            # labels=trans(label.cpu().data.numpy())
            labels = np.clip(label.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)

            nir = model.get_img_nir(data)
            nir = np.clip(nir.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)

            # labels = np.clip(label.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
            ssim_test = model.get_ssim(labels, result)
            psnr_test = model.get_psnr(labels, result)
            ssim_test_sum = ssim_test_sum + ssim_test
            psnr_test_sum = psnr_test_sum + psnr_test

            # color_img_sum2 = np.hstack([labels, result, nir])
            # color_img_sum2 = cv2.cvtColor(color_img_sum2, cv2.COLOR_BGR2RGB)
            # cv2.imwrite(
            #     r"F:/wxy_colorization/MUGAN-main/pictures/kaist/test07/" + 'test_' + str(opt.which_epoch) + '_' + str(i) + ".png",
            #     color_img_sum2)#如果 opt.which_epoch = 50 且 i = 10，那么最终的路径会是 E:/图像彩色化工程/MUGAN-main/pictures/test_50_10.png
            tt2.update(1)

        ssim_test_avg = ssim_test_sum / img_test_num
        psnr_test_avg = psnr_test_sum / img_test_num
        print("TestSSIM:")
        print(ssim_test_avg)
        print("TestPSNR:")
        print(psnr_test_avg)
        # f3 = open(r'F:\wxy_colorization\MUGAN-main\结果\each_epoch_test_traffic_gll.csv', 'a', newline='')#50, 0.8923, 32.45
        # f3 = open(r'F:\wxy_colorization\MUGAN-main\结果\each_epoch_test_monitoring_gll.csv', 'a', newline='')#50, 0.8923, 32.45
        # f3 = open(r'F:\wxy_colorization\MUGAN-main\结果\each_epoch_test_traffic_gll.csv', 'a', newline='')#50, 0.8923, 32.45
        csv_writer = csv.writer(f3)
        csv_writer.writerow([opt.which_epoch, ssim_test_avg, psnr_test_avg])
        f3.close()
