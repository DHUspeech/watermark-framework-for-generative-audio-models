import os
import sys
import torch
import torch.nn as nn
from diffwave.model import DiffWave
from base_network import get_mask_conv, get_fingerprint
from utils import load_model_state
from diffwave.params import AttrDict, params as base_params
from utils import *
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from dataset import LJSpeech
import argparse
from pystoi import stoi
from torch_pesq import PesqLoss
from decoder import WatermarkExtractor
from watermark import audio_to_mel_spectrogram
from skimage.metrics import structural_similarity as ssim
from Attacks import Attacker

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def hook_fn(module, args):
    return [args[0], fingerprint]


def get_fin_model(network, args):

    for p in network.parameters():
        p.requires_grad = False

    output_layers = []

    for name, layer in reversed(list(network.named_modules())):
        if isinstance(layer, nn.Conv1d) and 'output_projection' in name:
            output_layers.append((name, layer))
            if len(output_layers) == 5:
                break

    if len(output_layers) < 5:
        raise ValueError("Not enough output_projection layers to embed watermark.")

    for name, layer in output_layers:
        print(f"Embedding watermark in layer: {name}")
        name_list = name.split('.')
        temp_layer = network
        for i, name_part in enumerate(name_list):
            if i == len(name_list) - 1:
                setattr(temp_layer, name_part, get_mask_conv(getattr(temp_layer, name_part), device))
            else:
                temp_layer = getattr(temp_layer, name_part)

    print(f"Watermark embedding complete for {len(output_layers)} Conv1d layers.")

    network = load_model_state(network, torch.load(os.path.join(args.save_mask_path, args.mask_name + '_epoch_2.pth')))

    for p in network.parameters():
        p.requires_grad = False

    for name, layer in reversed(list(network.named_modules())):
        if isinstance(layer, get_mask_conv):
            name_list = name.split('.')
            temp_layer = network
            for i, name_part in enumerate(name_list):
                if i == len(name_list) - 1:
                    setattr(temp_layer, name_part, get_fingerprint(getattr(temp_layer, name_part), args.finger_dim))
                else:
                    temp_layer = getattr(temp_layer, name_part)

    for name, layer in reversed(list(network.named_modules())):
        if isinstance(layer, get_fingerprint):
            layer.w_mask[layer.w_mask < 3] = 0
            layer.w_mask[layer.w_mask >= 3] = 6
            layer.set_mask()

    network = network.cuda()
    network.eval()

    for name, layer in network.named_modules():
        if isinstance(layer, get_fingerprint):
            layer.register_forward_pre_hook(hook_fn)

    return network


mos_func = PesqLoss(0.5, sample_rate=22050)
dw_args = cal_param()


def test_model(model, extraction_model, ori_model, test_loader, args):

    attacker = Attacker()

    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        total_accuracy = 0.0
        total_stoi = 0.0
        total_mos = 0.0
        total_samples = 0
        total_ssim = 0.0

        with tqdm(test_loader, total=len(test_loader), ncols=0) as pbar:
            for index, mel_spectrogram in enumerate(pbar):
                mel_spectrogram = mel_spectrogram.to(device)

                fingers = torch.randint(0, 2, (args.batch_size, finger_dim), dtype=torch.float).to(device)
                global fingerprint
                fingerprint = fingers

                with torch.no_grad():
                    ori_audio = audio_sample(ori_model, mel_spectrogram, device, dw_args)
                    new_audio = audio_sample(model, mel_spectrogram, device, dw_args)
                    attacked = attacker(new_audio, choice=5, flag=True)
                    extracted_watermark = extraction_model(attacked.unsqueeze(1))

                extracted_watermark_binary = (extracted_watermark >= 0.5).float()
                correct_bits = (extracted_watermark_binary == fingers).sum().item()

                total_bits = torch.numel(fingers)
                batch_accuracy = correct_bits / total_bits
                total_accuracy += batch_accuracy * args.batch_size
                total_samples += args.batch_size

                aud_numpy = ori_audio[-1, :].cpu().detach().numpy()
                wmd_numpy = new_audio[-1, :].cpu().detach().numpy()
                stoi_score = stoi(aud_numpy, wmd_numpy, 22050)
                mos_score = mos_func.mos(ori_audio.cpu(), new_audio.cpu())

                ori_mel = audio_to_mel_spectrogram(aud_numpy)
                new_mel = audio_to_mel_spectrogram(wmd_numpy)
                ssim_score = ssim(ori_mel, new_mel, data_range=1.0)

                total_stoi += stoi_score * args.batch_size
                total_mos += mos_score.item() * args.batch_size
                total_ssim += ssim_score * args.batch_size

                for _ in range(args.batch_size):
                    os.makedirs(args.save_path_st, exist_ok=True)
                    os.makedirs(args.save_path_co, exist_ok=True)
                    save_audio_path = os.path.join(args.save_path_st, f'{index}_generated.wav')
                    torchaudio.save(save_audio_path, new_audio.cpu(), sample_rate=22050)
                    save_audio_path_original = os.path.join(args.save_path_co, f'{index}_original.wav')
                    torchaudio.save(save_audio_path_original, ori_audio.cpu(), sample_rate=22050)

                pbar.set_postfix({
                    'stoi_score': stoi_score,
                    'mos_score': mos_score.item(),
                    'ssim_score': ssim_score,
                    'accuracy': batch_accuracy
                })

        epoch_accuracy = total_accuracy / total_samples
        epoch_stoi = total_stoi / total_samples
        epoch_mos = total_mos / total_samples
        epoch_ssim = total_ssim / total_samples

        print(f"Epoch {epoch + 1} - Watermark Extraction Accuracy: {epoch_accuracy * 100:.2f}%")
        print(f"Epoch {epoch + 1} - Average STOI: {epoch_stoi:.4f}, Average MOS: {epoch_mos:.4f}")
        print(f"Epoch {epoch + 1} - Average SSIM: {epoch_ssim:.4f}")


def main(args):

    global finger_dim
    finger_dim = args.finger_dim

    test_dataset = LJSpeech(root=args.root_path)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, drop_last=True)

    ori_model = DiffWave(AttrDict(base_params))
    ori_checkpoint = torch.load(args.model_checkpoint_path)
    ori_model.load_state_dict(ori_checkpoint['model'])
    ori_model.eval()
    ori_model.to(device)

    model = DiffWave(AttrDict(base_params))
    model.to(device)
    model.load_state_dict(ori_checkpoint['model'])
    model = get_fin_model(model, args)
    watermarked_checkpoint = torch.load(os.path.join(args.save_watermark_path, 'diffwave-watermark_epoch_61.pth'))
    model.load_state_dict(watermarked_checkpoint)
    model.to(device)
    model.eval()

    extraction_model = WatermarkExtractor(num_bits=args.finger_dim)
    extraction_model_checkpoint = torch.load(
        os.path.join(args.save_watermark_path, 'diffwave-watermark_extractor_epoch_61.pth'))
    extraction_model.load_state_dict(extraction_model_checkpoint)
    extraction_model.to(device)
    extraction_model.eval()

    test_model(model, extraction_model, ori_model, test_loader, args)


def parse_args():
    parser = argparse.ArgumentParser(description='DiffWave Watermark Embedding and Extraction')

    # 添加超参数和路径配置
    parser.add_argument('--gpu', type=str, help='gpu id to train')
    parser.add_argument('--root-path', type=str, help='path to the dataset', default='/root/tmp/LJSpeech-1.1/val')
    parser.add_argument('--save-path', type=str, default='/root/tmp/LJSpeech-1.1/result', help='path to save generated audio files')
    parser.add_argument('--save-path-st', type=str, default='/root/tmp/LJSpeech-1.1/stego', help='path to save generated audio files')
    parser.add_argument('--save-path-co', type=str, default='/root/tmp/LJSpeech-1.1/cover', help='path to save generated audio files')
    parser.add_argument('--save-name', help='dir of checkpoints to save', default='diffwave-watermark')
    parser.add_argument('--save-watermark-path', type=str, default='/root/diffwave-master/src/checkpoints', help='path to save models with watermarks')
    parser.add_argument('--mask-name', type=str, default='diffwave_mask', help='prefix name for saving watermarked model checkpoints')
    parser.add_argument('--save-mask-path', type=str, help='path of mask checkpoints',default='/root/diffwave-master/src/checkpoints')
    parser.add_argument('--model-checkpoint-path', type=str, help='path to the pretrained model checkpoint', default='/root/diffwave-master/src/diffwave/model/diffwave.pt')
    parser.add_argument('--finger-dim', type=int, default=16, help='lenth of watermarking')
    parser.add_argument('--epochs', type=int, default=1, help='number of total epochs to test')
    parser.add_argument('--batch-size', type=int, default=1)


    return parser.parse_args()

# 修改 main 函数来接受 args
if __name__ == '__main__':
    args = parse_args()  # 调用解析函数
    main(args)
