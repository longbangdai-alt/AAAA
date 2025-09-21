import argparse
import copy
import csv
import datetime
import os
import random

import numpy as np
import torch
from torch.autograd import Variable

from ModalityDiscriminator import ModalityDiscriminator, SeparateLoss, ModalityDiscriminatorLoss
from client_PC_2024_11_12 import Client
# from client_PC_FDRNet_2025_1_10 import Client

from utils import get_model, print_learning_rates

from networks.SDDNet.networks.loss import BBCEWithLogitLoss


bce_logits = torch.nn.BCEWithLogitsLoss().cuda()
bbce = BBCEWithLogitLoss().cuda()

# Custom Losses
sep_loss = SeparateLoss().cuda()
discriminate_loss = ModalityDiscriminatorLoss().cuda()


def project_conflicting(grads, has_grads):

    # for i, g in enumerate(grads):
    #     print('Grad: {}  L2Norm: {}'.format(i, torch.norm(g)))

    shared = torch.stack(has_grads).prod(0).bool()  # [True, ...]
    pc_grad, num_task = copy.deepcopy(grads), len(grads)
    coefs = torch.ones(num_task, dtype=torch.float32, device=grads[0].device)  # [1., ...]

    for g_i in pc_grad:
        indices = list(range(num_task))
        random.shuffle(list(range(num_task)))
        random.shuffle(grads)
        for index in indices:
            g_j = grads[index]
            g_i_g_j = torch.dot(g_i, g_j)
            if g_i_g_j < 0:
                coef = g_i_g_j / (g_j.norm() ** 2)

                g_i -= coef * g_j
                coefs[index] -= coef

    # cosine sim
    # scalar = [0] * len(pc_grad)
    # for i in range(len(pc_grad)):
    #     similarity_sum = 0
    #     for j in range(len(pc_grad)):
    #         if i != j:
    #             similarity_sum += cosine_similarity(grads[i], grads[j])
    #
    #     # 假设相似性越小，权重越大
    #     scalar[i] = 1 / (1 + similarity_sum)  # 避免为零的情况

    # L2norm
    scalar = [torch.norm(pcg) for pcg in pc_grad]

    # 归一化权重
    total_weight = sum(scalar)
    scalar = [weight / total_weight for weight in scalar]
    # print('Cos Scalar: {}'.format(scalar))

    # L2norm = [torch.norm(pcg) for pcg in pc_grad]
    # avg_norm = sum(L2norm)/len(L2norm)
    # scalar = [avg_norm / w for w in L2norm]

    for i in range(len(pc_grad)):
        pc_grad[i] = pc_grad[i] * scalar[i]
        # print('Grad: {}  L2Norm: {}'.format(i, torch.norm(pc_grad[i])))

    # ------------ Merge ----------------------

    merged_grad = torch.zeros_like(grads[0]).to(grads[0].device)

    # merged_grad[shared] = torch.stack([g[shared] for g in pc_grad]).mean(dim=0)  # mean
    merged_grad[shared] = torch.stack([g[shared] for g in pc_grad]).sum(dim=0)  # sum
    merged_grad[~shared] = torch.stack([g[~shared] for g in pc_grad]).sum(dim=0)

    return merged_grad


def unflatten_grad(grads, shapes):
    unflatten_grad, idx = [], 0
    for shape in shapes:
        length = np.prod(shape)
        unflatten_grad.append(grads[idx:idx + length].view(shape).clone())
        idx += length
    return unflatten_grad


def train_model_PC(args, nodes, discriminator_1, discriminator_2, optimizer_discriminator_1, optimizer_discriminator_2):

    lambda_sep = 0.05
    lambda_ama = 0.005
    lambda_ame = 0.005
    lambda_sp = 0.01

    # SDDNet
    # lambda_sep = 1
    # lambda_ama = 0.01
    # lambda_ame = 0.01
    # lambda_sp = 0.05

    # ------------------------------------ For Each Node ----------------------------------------
    iters_private = []
    iters_shared = []
    for node in nodes:
        node.model_private.train()
        node.model_shared.train()
        iters_private.append(iter(node.data_loader_private))
        iters_shared.append(iter(node.data_loader_shared))

    epoch_loss_private = [0, 0, 0]
    epoch_loss_shared = [0, 0, 0]
    epoch_loss_sep = [0, 0, 0]
    epoch_loss_ama = 0
    epoch_loss_ame = 0
    epoch_loss_sp = 0

    max_iter = max(len(nodes[0].data_loader_private), len(nodes[1].data_loader_private), len(nodes[2].data_loader_private))

    # ------------------------------------ Iteration -------------------------------------------------------
    for i in range(max_iter):
        # print('Iteration [{}/{}]'.format(i, max_iter))
        # start_time = time.time()

        # Shared Branch ------------------------------------------------------------------------------------
        grads, shapes, has_grads = [], [], []
        for n, node in enumerate(nodes):
            # print('Iteration [{}/{}] Node {}'.format(i, max_iter, n))
            node.model_private.eval()
            node.model_shared.train()

            if args.method == 'FDRNet':
                data = next(iters_shared[n])
                inputs_shared, labels_shared = data['image_input'].cuda(), data['gt'].cuda()
            else:
                inputs_shared, labels_shared = next(iters_shared[n])
                inputs_shared = Variable(inputs_shared).cuda()
                labels_shared = Variable(labels_shared).cuda()

            node.optimizer_shared.zero_grad()
            optimizer_discriminator_1.zero_grad()
            optimizer_discriminator_2.zero_grad()

            loss_shared, features_shared_1, features_shared_2 = node.train_batch(inputs_shared, labels_shared, is_private=False)

            # Separate Loss ---------------------------------
            with torch.no_grad():
                if args.method == 'SDCMNet':
                    _, _, [private_features_1, private_features_2] = node.model_private(inputs_shared.clone())  # SDCMNet 32x256
                if args.method == 'SDDNet':
                    private_features_1, private_features_2 = node.model_private(inputs_shared.clone())['high_feature']  # SDDNet 384x16x16 232
                if args.method == 'BDRAR':
                    _, [private_features_1, private_features_2] = node.model_private(inputs_shared.clone())  # BDRAR 2048x16
                if args.method == 'DSC':
                    _, _, _, _, _, _, _, [private_features_1, private_features_2] = node.model_private(inputs_shared.clone())  # DSC 2048x16
                if args.method == 'FDRNet':
                    _, [private_features_1, private_features_2] = node.model_private(inputs_shared.clone())  # FDRNet 32x256
                if args.method == 'SwinShadow':
                    _, _, _, _, _, _, _, [private_features_1, private_features_2] = node.model_private(inputs_shared.clone())  # SwinShadow 768x12

            # print(private_features_1.shape)
            # print(private_features_2.shape)

            private_features_1.detach()
            private_features_2.detach()
            # print('feature shape: {}'.format(shared_features.shape))
            loss_sep = sep_loss(features_shared_1, private_features_1) + sep_loss(features_shared_2, private_features_2) # Separate Loss

            # Modality Discriminator Loss -------------------
            modality_logits_private_1, g_normalized_private_1, W_normalized_private_1 = discriminator_1(private_features_1)
            modality_logits_shared_1, g_normalized_shared_1, W_normalized_shared_1 = discriminator_1(features_shared_1)
            modality_logits_private_2, g_normalized_private_2, W_normalized_private_2 = discriminator_2(private_features_2)
            modality_logits_shared_2, g_normalized_shared_2, W_normalized_shared_2 = discriminator_2(features_shared_2)

            del private_features_1
            del private_features_2

            # Create Modality Labels
            labels_modality = torch.tensor([n for i in range(inputs_shared.shape[0])])
            labels_modality = Variable(labels_modality).cuda()

            loss_sp1, loss_a1, loss_e1 = discriminate_loss(modality_logits_private_1, modality_logits_shared_1, labels_modality, W_normalized_private_1)
            loss_sp2, loss_a2, loss_e2 = discriminate_loss(modality_logits_private_2, modality_logits_shared_2, labels_modality, W_normalized_private_2)
            loss_modality_discriminator = lambda_sp * (loss_sp1 + loss_sp2) - lambda_ama * (loss_a1 + loss_a2)

            epoch_loss_shared[n] += loss_shared.item()
            epoch_loss_sep[n] += lambda_sep * loss_sep.item()
            epoch_loss_ama += lambda_ama * (loss_a1.item() + loss_a2.item())
            # epoch_loss_ame += lambda_ame * loss_e.item()
            epoch_loss_sp += lambda_sp * (loss_sp1.item() + loss_sp2.item())

            loss_shared_all = loss_shared + lambda_sep * loss_sep + loss_modality_discriminator

            loss_shared_all.backward()
            optimizer_discriminator_1.step()
            optimizer_discriminator_2.step()

            # Get Grad
            grad, shape, has_grad = [], [], []
            for group in node.optimizer_shared.param_groups:  # only 1 group
                for p in group['params']:
                    if p.grad is None:
                        shape.append(p.shape)
                        grad.append(torch.zeros_like(p).to(p.device))
                        has_grad.append(torch.zeros_like(p).to(p.device))
                        continue
                    shape.append(p.grad.shape)
                    grad.append(p.grad)
                    has_grad.append(torch.ones_like(p).to(p.device))
            # Flatten
            flatten_grad = torch.cat([g.flatten() for g in grad])
            flatten_has_grad = torch.cat([g.flatten() for g in has_grad])
            # Append
            shapes.append(shape)
            grads.append(flatten_grad)
            has_grads.append(flatten_has_grad)

        # ------ After Each Iteration ---------------------
        # PC
        pc_grad = project_conflicting(grads, has_grads)
        # Avg
        # pc_grad = torch.zeros_like(grads[0])
        # for g in grads:
        #     pc_grad = pc_grad + g
        # pc_grad = pc_grad / len(grads)

        grad_modified = unflatten_grad(pc_grad, shapes[0])

        # Update Grad
        for node in nodes:
            idx = 0
            for group in node.optimizer_shared.param_groups:
                for p in group['params']:
                    p.grad = grad_modified[idx]
                    idx += 1

        for node in nodes:
            node.optimizer_shared.step()
        # # 清理显存
        # torch.cuda.empty_cache()

    # Private Branch ---------------------------------------------------------------------------------------
        for n, node in enumerate(nodes):
        # for i in range(max_iter):
            node.model_private.train()
            node.model_shared.eval()

            if args.method == 'FDRNet':
                data = next(iters_private[n])
                inputs_private, labels_private = data['image_input'].cuda(), data['gt'].cuda()
            else:
                inputs_private, labels_private = next(iters_private[n])
                inputs_private = Variable(inputs_private).cuda()
                labels_private = Variable(labels_private).cuda()

            node.optimizer_private.zero_grad()
            optimizer_discriminator_1.zero_grad()
            optimizer_discriminator_2.zero_grad()

            loss_private, features_private_1, features_private_2 = node.train_batch(inputs_private, labels_private, is_private=True)

            # Separate Loss ---------------------------------
            with torch.no_grad():
                if args.method == 'SDCMNet':
                    _, _, [shared_features_1, shared_features_2] = node.model_shared(inputs_private.clone())  # SDCMNet 32x256
                if args.method == 'SDDNet':
                    shared_features_1, shared_features_2 = node.model_shared(inputs_private.clone())['high_feature']  # SDDNet 32x256
                if args.method == 'BDRAR':
                    _, [shared_features_1, shared_features_2] = node.model_shared(inputs_private.clone())  # BDRAR 2048x16
                if args.method == 'DSC':
                    _, _, _, _, _, _, _, [shared_features_1, shared_features_2] = node.model_shared(inputs_private.clone())  # DSC 2048x16
                if args.method == 'FDRNet':
                    _, [shared_features_1, shared_features_2] = node.model_shared(inputs_private.clone())  # FDRNet 32x256
                if args.method == 'SwinShadow':
                    _, _, _, _, _, _, _, [shared_features_1, shared_features_2] = node.model_shared(inputs_private.clone())  # SwinShadow 768x12

            shared_features_1.detach()
            shared_features_2.detach()
            # print('feature shape: {}'.format(shared_features.shape))
            loss_sep = sep_loss(features_private_1, shared_features_1) + sep_loss(features_private_2, shared_features_2)  # Separate Loss

            # Modality Discriminator Loss -------------------
            modality_logits_private_1, g_normalized_private_1, W_normalized_private_1 = discriminator_1(features_private_1)
            modality_logits_shared_1, g_normalized_shared_1, W_normalized_shared_1 = discriminator_1(shared_features_1)
            modality_logits_private_2, g_normalized_private_2, W_normalized_private_2 = discriminator_2(features_private_2)
            modality_logits_shared_2, g_normalized_shared_2, W_normalized_shared_2 = discriminator_2(shared_features_2)

            del shared_features_1
            del shared_features_2

            # Create Modality Labels
            labels_modality = torch.tensor([n for i in range(inputs_private.shape[0])])
            labels_modality = Variable(labels_modality).cuda()

            loss_sp1, loss_a1, loss_e1 = discriminate_loss(modality_logits_private_1, modality_logits_shared_1, labels_modality, W_normalized_private_1)
            loss_sp2, loss_a2, loss_e2 = discriminate_loss(modality_logits_private_2, modality_logits_shared_2, labels_modality, W_normalized_private_2)
            loss_modality_discriminator = lambda_sp * (loss_sp1 + loss_sp2) + lambda_ame * (loss_e2 + loss_e2)

            epoch_loss_private[n] += loss_private.item()
            epoch_loss_sep[n] += lambda_sep * loss_sep.item()
            # epoch_loss_ama += lambda_ama * loss_a.item()
            epoch_loss_ame += lambda_ame * (loss_e1.item() + loss_e2.item())
            epoch_loss_sp += lambda_sp * (loss_sp1.item() + loss_sp2.item())

            loss_private_all = loss_private + lambda_sep * loss_sep + loss_modality_discriminator
            # loss_private_all = loss_private + lambda_sep * loss_sep
            # loss_private_all = loss_private + loss_modality_discriminator
            # loss_private_all = loss_private

            loss_private_all.backward()
            node.optimizer_private.step()
            optimizer_discriminator_1.step()
            optimizer_discriminator_2.step()

        # end_time = time.time()
        # elapsed_time = end_time - start_time
        # print('Iteration Time Consuming: {}'.format(elapsed_time))

    for n, node in enumerate(nodes):
        print('Node_{} | Epoch Private Loss:{} | Epoch Shared Loss:{} | Epoch Separate Loss:{}'.format(node.client_name, epoch_loss_private[n], epoch_loss_shared[n], epoch_loss_sep[n]))

    print('Modality Discriminator | Loss_ama:{}  Loss_ame:{}  Loss_sp:{}'.format(epoch_loss_ama, epoch_loss_ame, epoch_loss_sp))

    return epoch_loss_private, epoch_loss_shared, epoch_loss_sep, epoch_loss_ama, epoch_loss_ame, epoch_loss_sp


def train_model_warmup(args, nodes):

    # ------------------------------------ For Each Node ----------------------------------------
    iters_private = []
    iters_shared = []
    for node in nodes:
        node.model_private.train()
        node.model_shared.train()
        iters_private.append(iter(node.data_loader_private))
        iters_shared.append(iter(node.data_loader_shared))

    epoch_loss_private = [0, 0, 0]
    epoch_loss_shared = [0, 0, 0]
    epoch_loss_sep = [0, 0, 0]
    epoch_loss_ama = 0
    epoch_loss_ame = 0
    epoch_loss_sp = 0

    max_iter = max(len(nodes[0].data_loader_private), len(nodes[1].data_loader_private), len(nodes[2].data_loader_private))

    # ------------------------------------ Iteration -------------------------------------------------------
    for i in range(max_iter):
        # print('Iteration [{}/{}]'.format(i, max_iter))
        # start_time = time.time()

        # Shared Branch ------------------------------------------------------------------------------------
        grads, shapes, has_grads = [], [], []
        for n, node in enumerate(nodes):
            # print('Iteration [{}/{}] Node {}'.format(i, max_iter, n))
            node.model_private.eval()
            node.model_shared.train()

            if args.method == 'FDRNet':
                data = next(iters_shared[n])
                inputs_shared, labels_shared = data['image_input'].cuda(), data['gt'].cuda()
            else:
                inputs_shared, labels_shared = next(iters_shared[n])
                inputs_shared = Variable(inputs_shared).cuda()
                labels_shared = Variable(labels_shared).cuda()

            node.optimizer_shared.zero_grad()

            loss_shared, features_shared_1, features_shared_2 = node.train_batch(inputs_shared, labels_shared, is_private=False)
            loss_shared_all = loss_shared

            epoch_loss_shared[n] += loss_shared.item()

            loss_shared_all.backward()

            # Get Grad
            grad, shape, has_grad = [], [], []
            for group in node.optimizer_shared.param_groups:  # only 1 group
                for p in group['params']:
                    if p.grad is None:
                        shape.append(p.shape)
                        grad.append(torch.zeros_like(p).to(p.device))
                        has_grad.append(torch.zeros_like(p).to(p.device))
                        continue
                    shape.append(p.grad.shape)
                    grad.append(p.grad)
                    has_grad.append(torch.ones_like(p).to(p.device))
            # Flatten
            flatten_grad = torch.cat([g.flatten() for g in grad])
            flatten_has_grad = torch.cat([g.flatten() for g in has_grad])
            # Append
            shapes.append(shape)
            grads.append(flatten_grad)
            has_grads.append(flatten_has_grad)

        # ------ After Each Iteration ---------------------
        # PC
        pc_grad = project_conflicting(grads, has_grads)
        # Avg
        # pc_grad = torch.zeros_like(grads[0])
        # for g in grads:
        #     pc_grad = pc_grad + g
        # pc_grad = pc_grad / len(grads)

        grad_modified = unflatten_grad(pc_grad, shapes[0])

        # Update Grad
        for node in nodes:
            idx = 0
            for group in node.optimizer_shared.param_groups:
                for p in group['params']:
                    p.grad = grad_modified[idx]
                    idx += 1

        for node in nodes:
            node.optimizer_shared.step()
        # # 清理显存
        # torch.cuda.empty_cache()

    # Private Branch ---------------------------------------------------------------------------------------
        for n, node in enumerate(nodes):
        # for i in range(max_iter):
            node.model_private.train()
            node.model_shared.eval()

            if args.method == 'FDRNet':
                data = next(iters_private[n])
                inputs_private, labels_private = data['image_input'].cuda(), data['gt'].cuda()
            else:
                inputs_private, labels_private = next(iters_private[n])
                inputs_private = Variable(inputs_private).cuda()
                labels_private = Variable(labels_private).cuda()

            node.optimizer_private.zero_grad()

            loss_private, features_private_1, features_shared_2 = node.train_batch(inputs_private, labels_private, is_private=True)

            epoch_loss_private[n] += loss_private.item()

            loss_private_all = loss_private

            loss_private_all.backward()
            node.optimizer_private.step()

        # end_time = time.time()
        # elapsed_time = end_time - start_time
        # print('Iteration Time Consuming: {}'.format(elapsed_time))


    for n, node in enumerate(nodes):
        print('Node_{} | Epoch Private Loss:{} | Epoch Shared Loss:{} | Epoch Separate Loss:{}'.format(node.client_name, epoch_loss_private[n], epoch_loss_shared[n], epoch_loss_sep[n]))

    print('Modality Discriminator | Loss_ama:{}  Loss_ame:{}  Loss_sp:{}'.format(epoch_loss_ama, epoch_loss_ame, epoch_loss_sp))

    return epoch_loss_private, epoch_loss_shared, epoch_loss_sep, epoch_loss_ama, epoch_loss_ame, epoch_loss_sp


def main(args):
    """
    Train-Private Train-Shared
    Aggregate-Shared+ProjectConflict
    Inference-Private+Shared
    """

    node_name = ['ISTD', 'SBU', 'CUHK']
    nodes = []
    num_client = len(node_name)
    name2idx = {'ISTD': 0, 'SBU': 1, 'UCF': 2, 'CUHK': 3}
    ber_result = [[], [], [], []]
    ber_resultp = [[], [], [], []]
    ber_results = [[], [], [], []]
    loss_result_private = [[], [], []]
    loss_result_shared = [[], [], []]
    loss_result_sep = [[], [], []]
    loss_result_ama = []
    loss_result_ame = []
    loss_result_sp = []
    MD_in_channel_1 = {'SwinShadow': 768, 'SDDNet': 384, 'SDCMNet': 384, 'FDRNet': 32, 'DSC': 2048, 'BDRAR': 2048}
    MD_in_channel_2 = {'SwinShadow': 768, 'SDDNet': 232, 'SDCMNet': 232, 'FDRNet': 32, 'DSC': 1024, 'BDRAR': 1024}

    # Global Model
    model_global = get_model(args)
    w_g = model_global.state_dict()

    # Initialize Nodes
    for i in range(num_client):
        node = Client(args, node_name[i])
        node.model_private.load_state_dict(w_g)
        node.model_shared.load_state_dict(w_g)
        nodes.append(node)

    modality_discriminator_1 = ModalityDiscriminator(input_dim=MD_in_channel_1[args.method], hidden_dim=128, num_modalities=len(nodes)).cuda().train()
    optimizer_discriminator_1 = torch.optim.Adamax([{'params': modality_discriminator_1.parameters()}], lr=args.lr)
    modality_discriminator_2 = ModalityDiscriminator(input_dim=MD_in_channel_2[args.method], hidden_dim=128, num_modalities=len(nodes)).cuda().train()
    optimizer_discriminator_2 = torch.optim.Adamax([{'params': modality_discriminator_2.parameters()}], lr=args.lr)


    max_epoch = 15
    warmup_epoch = 0

    for epoch in range(args.epochs):
        print('\n--------------------------- Epoch {} --------------------------'.format(epoch))

        if args.method == 'FDRNet':
            for node in nodes:
                node.model_shared.fr.set_mu(1 - (epoch / max_epoch) ** 2)
                node.model_private.fr.set_mu(1 - (epoch / max_epoch) ** 2)
                print('Current Mu: {}'.format(node.model_shared.fr.mu))
                print('Current Mu: {}'.format(node.model_private.fr.mu))
        # CL
        if epoch >= warmup_epoch:
            epoch_loss_private, epoch_loss_shared, epoch_loss_sep, epoch_loss_ama, epoch_loss_ame, epoch_loss_sp = \
                train_model_PC(args, nodes, modality_discriminator_1, modality_discriminator_2, optimizer_discriminator_1, optimizer_discriminator_2)
        else:
            epoch_loss_private, epoch_loss_shared, epoch_loss_sep, epoch_loss_ama, epoch_loss_ame, epoch_loss_sp = \
                train_model_warmup(args, nodes)

        for nidx in range(len(nodes)):
            loss_result_private[nidx].append(epoch_loss_private[nidx])
            loss_result_shared[nidx].append(epoch_loss_shared[nidx])
            loss_result_sep[nidx].append(epoch_loss_sep[nidx])
        loss_result_ama.append(epoch_loss_ama)
        loss_result_ame.append(epoch_loss_ame)
        loss_result_sp.append(epoch_loss_sp)

        # Test ----------------------------------------------------------------------------------
        for node in nodes:
            test_BER = node.test(epoch=epoch)
            test_BERp = node.test_private(epoch=epoch)
            test_BERs = node.test_shared(epoch=epoch)
            # Logs
            ber_result[name2idx[node.client_name]].append(test_BER)
            ber_resultp[name2idx[node.client_name]].append(test_BERp)
            ber_results[name2idx[node.client_name]].append(test_BERs)
            # Extra Test on UCF dataset For the SBU Client
            if node.client_name == 'SBU':
                test_BER = node.test(epoch=epoch, test_name='UCF')
                test_BERp = node.test_private(epoch=epoch, test_name='UCF')
                test_BERs = node.test_shared(epoch=epoch, test_name='UCF')
                ber_result[2].append(test_BER)
                ber_resultp[2].append(test_BERp)
                ber_results[2].append(test_BERs)

        # Save Logs ----------------------------------------------------------------------------------
        with open(args.exp_path + '/BER.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(len(ber_result)):
                writer.writerow(ber_result[i])
        with open(args.exp_path + '/BERp.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(len(ber_resultp)):
                writer.writerow(ber_resultp[i])
        with open(args.exp_path + '/BERs.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(len(ber_results)):
                writer.writerow(ber_results[i])

        with open(args.exp_path + '/Loss_private.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(len(loss_result_private)):
                writer.writerow(loss_result_private[i])
        with open(args.exp_path + '/Loss_shared.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(len(loss_result_shared)):
                writer.writerow(loss_result_shared[i])
        with open(args.exp_path + '/Loss_sep.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            for i in range(len(loss_result_sep)):
                writer.writerow(loss_result_sep[i])
        with open(args.exp_path + '/Loss_MD.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(loss_result_ama)
            writer.writerow(loss_result_ame)
            writer.writerow(loss_result_sp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Model
    # parser.add_argument('--method', type=str, default='UNet', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='SDCMNet', help='which approach to use.')
    parser.add_argument('--method', type=str, default='SDDNet', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='BDRAR', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='DSC', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='FDRNet', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='SwinShadow', help='which approach to use.')

    # Training
    parser.add_argument('--device', type=str, default='cuda', help='divece.')
    parser.add_argument('--lr', type=float, default=1e-3, help='initial learning rate.')
    parser.add_argument('--batchsize', type=int, default=8, help='batchsize.')
    parser.add_argument('--epochs', type=int, default=80, help='supervised training epochs.')
    parser.add_argument('--tao', type=int, default=1, help='supervised training epochs.')

    # Dataset
    parser.add_argument('--root', type=str, default='./dataset', help='dataset root path.')

    # Exp Name
    time_now = datetime.datetime.now()
    exp_name = '/SDDNet_PC_DD_DC_double_bs8_1e-3_{}_{}_{}_{}_eta_0.005_0.001_0.005_0'.format(time_now.month, time_now.day, time_now.hour, time_now.minute)
    os.mkdir('./model' + exp_name)
    parser.add_argument('--exp_path', type=str, default='./model' + exp_name, help='experiment name.')

    _args = parser.parse_args()

    main(_args)
