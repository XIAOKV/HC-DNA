# -*-coding:utf-8-*-


import os
import sys
import logging
import time
from ignite.engine import Engine
import math
import random
import numpy as np
import torch
import xlwt
import threading
from torch.utils.data import DataLoader
from utils.util import seq_to_rnaindex_and_onehot, post_process,postprocess_sort,conflict_sort,adjust_contact_matrix,DNAProcessor,constraint_internal


# class DefaultDataFunc(data):
#     def __init__(self):
#         super().__init__()
class DefaultDataFunc(object):
    default_num = 4 # N-arm
    default_length = 14  # Target-pairing-region length.
    kernel_len = 3  # Symmetric core length.
    default_CG_percent = [40, 60]
    @classmethod
    def set_default_num(cls, new_num):
        cls.default_num = new_num

    @classmethod
    def set_default_length(cls, new_length):
        cls.default_length = new_length
    @classmethod
    def set_kernel_len(cls, new_kernel_len):
        cls.kernel_len = new_kernel_len
    @classmethod
    def set_default_CG_percent(cls, new_CG_percent):
        cls.default_CG_percent = new_CG_percent
    def __init__(self):
        # self.default_num = 4  # N-arm
        # self.default_length = 12
        # self.default_CG_percent = [40, 60]
        self.default_head = [1]
        self.min_percent_seq_base = 8
        #self.kernel_len = 2
        self.kernel_CG_percent = [30, 70]
        self.start_temperature = 100
        self.stop_temperature = 0.13
        self.temperature_decay = 0.988
        self.temperature_raise = 0.07  # Maximum permitted score deterioration.
        self.melt_single_sequence = 0  # Minimum melting temperature.
        self.temperature_statistics = -4.9  # Matrix-score difference threshold.
        self.sum_Freedom_energy_min = -20  # Upper free-energy bound.
        self.sum_Freedom_energy_max = -100  # Lower free-energy bound.
        self.nopair_max_energy = -7.00
        self.pair_rule_4 = [[0, 3, 7, 4], [2, 5, 1, 6]]
        self.pair_rule_5 = [[0, 5, 9, 6], [2, 7, 1, 8], [3, 4]]
        self.pair_rule_6 = [[0, 5, 11, 6], [2, 7, 1, 8], [4, 9, 3, 10]]
        self.linker_len = 1  # Linker length.
        self.flexsection_1 = [1]
        self.flexsection_2 = [1, 1]
        self.flexsection_3 = [[1, 3, 1], [1, 4, 1], [1, 1, 1]]
        self.flexsection_num = 3
        if self.linker_len == 1:
            self.link_type = self.flexsection_1
        elif self.linker_len == 2:
            self.link_type = self.flexsection_2
        elif self.linker_len == 3:
            self.link_type = self.flexsection_3[self.flexsection_num]
        elif self.linker_len == 0:
            self.link_type = []




# Calculate free energy, entropy, and enthalpy for one strand.
class EnergyCompute(object):
    def __init__(self, seq):
        self.seq = seq
        if self.seq.shape[0] <= self.seq.shape[1]:
            self.len_ran_seq = self.seq.shape[1]
        else:
            self.len_ran_seq = self.seq.shape[0]

    # Calculate strand free energy.
    def sumGenergy(self, energy_g_list):
        F_nor_score = 0
        for i in range(self.len_ran_seq - 1):
            F_nor_score += energy_g_list[self.seq[0][i] * 10 + self.seq[0][i + 1]]
        return F_nor_score

    # Calculate strand entropy.
    def sumSenergy(self, genergy_S_list, sum_F):
        if self.seq[0][0] == 1 or self.seq[0][0] == 2:
            deltaS = sum_F - 4.1
        elif self.seq[0][0] == 3 or self.seq[0][0] == 4:
            deltaS = sum_F + 2.8
        if self.seq[0][self.len_ran_seq - 1] == 1 or self.seq[0][self.len_ran_seq - 1] == 2:
            deltaS = deltaS - 4.1
        elif self.seq[0][self.len_ran_seq - 1] == 3 or self.seq[0][self.len_ran_seq - 1] == 4:
            deltaS = deltaS + 2.8
        return deltaS

    # Calculate strand enthalpy.
    def sumHenergy(self, energy_H_list, sum_F):
        if self.seq[0][0] == 1 or self.seq[0][0] == 2:
            deltaH = sum_F - 2.3
        elif self.seq[0][0] == 3 or self.seq[0][0] == 4:
            deltaH = sum_F - 0.1
        if self.seq[0][self.len_ran_seq - 1] == 1 or self.seq[0][self.len_ran_seq - 1] == 2:
            deltaH = deltaH - 2.3
        elif self.seq[0][self.len_ran_seq - 1] == 3 or self.seq[0][self.len_ran_seq - 1] == 4:
            deltaH = deltaH - 0.1
        return deltaH

# Calculate melting temperature.
class MeltTm():
    def __init__(self, seq, deltaS, deltaH):
        self.seq = seq
        self.deltaS = deltaS
        self.deltaH = deltaH

    def meltTm(self):
        # A 2.5 mM Mg2+ PCR condition is approximated as 0.35 M Na+.
        delta_Na = self.deltaS - (0.368 * (self.seq.shape[1] - 1) * math.log(0.35))
        flag_self_complementary = self.selfComplementary(self.seq)
        C = 10 ** -7 if flag_self_complementary == 1 else (10 ** -7) / 4
        Tm = lambda h, s, c: (-h * 1000 / (-s + 1.987 * math.log(c))) - 273.15
        tm = Tm(self.deltaH, delta_Na, C)
        return tm

    # Determine whether the strand is self-complementary.
    def selfComplementary(self, seq):
        flag, seq_len = 0, seq.shape[1]
        for i in range(seq_len // 2):
            if seq[0][i] == 1 and seq[0][seq_len - 1 - i - seq_len % 2] == 2:
                flag = 1
            elif seq[0][i] == 2 and seq[0][seq_len - 1 - i - seq_len % 2] == 1:
                flag = 1
            elif seq[0][i] == 3 and seq[0][seq_len - 1 - i - seq_len % 2] == 4:
                flag = 1
            elif seq[0][i] == 4 and seq[0][seq_len - 1 - i - seq_len % 2] == 3:
                flag = 1
            else:
                flag = 0
                break
        return flag

    # Shared sequence utilities.
class BaseFunction(DefaultDataFunc):
    def __init__(self):
        super().__init__()

    # Detect three or more consecutive identical bases.
    def none3ATCG(self, seq):
        flag = [0, 0, 0, 0]
        for i in range(1, 5):
            temp_len = 1
            index_X = np.where(seq == i)[1]
            len_X = len(index_X)
            if len_X >= 3:
                if self.linker_len :
                    if (len(self.default_head)+self.default_length) in index_X:
                        index_X = np.delete(index_X, np.where(index_X == (len(self.default_head)+self.default_length)))
                        len_X -=1
                for j in range(len_X - 1):
                    if index_X[j] == index_X[j + 1] - 1:
                        temp_len += 1
                        if temp_len >= 3:
                            flag[i - 1] = 1
                            break
                    else:
                        temp_len = 1
        return flag

    # Check whether a target-pairing region satisfies all constraints.
    def singleShortMeet(self, ran_seq, short_seq_len):
        bool_3ATCG = True if 1 in self.none3ATCG(ran_seq) else False
        # Calculate free energy and melting temperature.
        energy_ = EnergyCompute(ran_seq)
        sum_G_energy = energy_.sumGenergy(energy_G_list)
        sum_S_energy = energy_.sumSenergy(energy_S_list, \
                                          energy_.sumGenergy(energy_S_list))
        sum_H_energy = energy_.sumHenergy(energy_H_list, \
                                          energy_.sumGenergy(energy_H_list))
        melt_Tm = MeltTm(ran_seq, sum_S_energy, sum_H_energy).meltTm()
        ran_seq_rev = ran_seq[:, :: -1]
        # Evaluate the reversed strand.
        energy_rev = EnergyCompute(ran_seq_rev)
        sum_G_energy_rev = energy_rev.sumGenergy(energy_G_list)
        sum_S_energy_rev = energy_rev.sumSenergy(energy_S_list, \
                                                 energy_rev.sumGenergy(energy_S_list))
        sum_H_energy_rev = energy_rev.sumHenergy(energy_H_list, \
                                                 energy_rev.sumGenergy(energy_H_list))
        meltTm_rev = MeltTm(ran_seq_rev, sum_S_energy_rev, sum_H_energy_rev).meltTm()
        # Apply the melting-temperature constraint to both orientations.
        flag_meltTm = True if melt_Tm > self.melt_single_sequence else False
        flag_meltTm_rev = True if meltTm_rev > self.melt_single_sequence else False
        meltTm_bool = True if False in [flag_meltTm, flag_meltTm_rev] else False
        # Calculate base frequencies and percentages.
        frequent_ATCG = np.bincount(ran_seq[0])
        frequent_ATCG = np.delete(frequent_ATCG, 0, 0)
        percent_ATCG = (frequent_ATCG / short_seq_len) * 100
        # Check base-composition constraints.
        element_lack = True if frequent_ATCG.shape[0] < 4 else False
        percent_min_seqbase = True if (True in (percent_ATCG < self.min_percent_seq_base)) else False
        percent_base_bool = True if (True in [element_lack, percent_min_seqbase]) else False
        CG_percent_bool = False if (self.default_CG_percent[0] <= (percent_ATCG[0] + percent_ATCG[1]) <=\
                                    self.default_CG_percent[1]) else True  # A+T ->40~60
        percent_differ_bool = True if (max(percent_ATCG) - min(percent_ATCG)) > 35 else False
        # Check strand free-energy constraints.
        energyG_seq_bool = False if self.sum_Freedom_energy_max <= sum_G_energy <=\
                                    self.sum_Freedom_energy_min else True
        energyG_seq_rev_bool = False if self.sum_Freedom_energy_max <= sum_G_energy_rev <=\
                                        self.sum_Freedom_energy_min else True
        # meet_all_condition = 1 if (percent_base_bool or bool_3ATCG or  CG_percent_bool or  meltTm_bool  or energyG_seq_bool or energyG_seq_rev_bool) else 0
        if percent_base_bool == True or \
                bool_3ATCG == True or \
                CG_percent_bool == True or \
                meltTm_bool == True or \
                energyG_seq_bool == True or \
                energyG_seq_rev_bool == True or \
                percent_differ_bool == True:
            meet_all_condition = 1
        else:
            meet_all_condition = 0
        return meet_all_condition,percent_base_bool,bool_3ATCG,CG_percent_bool,meltTm_bool,energyG_seq_bool,energyG_seq_rev_bool,percent_differ_bool,sum_G_energy,meltTm_rev

    # Return the complement and reverse complement.
    def getAnotherSeq(self, another_seq):
        seq_shape = another_seq.shape[1]
        other_seq = np.zeros([1, seq_shape], dtype=int)
        position_A = np.where(another_seq == 1)[1]
        position_T = np.where(another_seq == 2)[1]
        position_C = np.where(another_seq == 3)[1]
        position_G = np.where(another_seq == 4)[1]
        other_seq[0, position_A] = 2
        other_seq[0, position_T] = 1
        other_seq[0, position_C] = 4
        other_seq[0, position_G] = 3
        other_seq_rev = other_seq[:, ::-1]
        return other_seq, other_seq_rev

# Initialize sequence designs from the configured constraints.
class InitSequence(BaseFunction):
    def __init__(self):
        super().__init__()

    # Assemble full strands by Watson-Crick complementarity.
    def completeSeq(self):
        template_strand = self.halfShortSeq()
        pair_short_seq = np.zeros([self.default_num, self.default_length], dtype=int)
        for i, seq in enumerate(template_strand):
            seq_ = seq.reshape(1, self.default_length)
            _, pair_short_seq[(i + self.default_num - 1) % (self.default_num)] =\
                self.getAnotherSeq(seq_)
        try:
            header = np.array([[self.default_head]] * self.default_num)
            add_header = header.reshape(self.default_num, 1)
            linker = np.array([[self.link_type]] * self.default_num)
            add_linker = linker.reshape(self.default_num, 1)
            complete_sequence = np.hstack((add_header, template_strand, add_linker, pair_short_seq))
        except :
            if self.default_head == [] and self.link_type != [] :
                linker = np.array([[self.link_type]] * self.default_num)
                add_linker = linker.reshape(self.default_num, 1)
                complete_sequence = np.hstack((template_strand, add_linker, pair_short_seq))
            elif self.default_head != [] and self.link_type == [] :
                header = np.array([[self.default_head]] * self.default_num)
                add_header = header.reshape(self.default_num, 1)
                complete_sequence = np.hstack((add_header, template_strand, pair_short_seq))
            elif self.default_head == [] and self.link_type == [] :
                complete_sequence = np.hstack((template_strand, pair_short_seq))
        return complete_sequence


    # Initialize target-pairing regions outside the symmetric core.
    def halfShortSeq(self):
        if self.kernel_len != 0:
            half_kernel_seq = self.allocateInitSeq()
        elif self.kernel_len == 0:
            half_kernel_seq = np.zeros((self.default_num, self.default_length), dtype= int)

        except_kernel_len = self.default_length - self.kernel_len

        for i, kernel_seq in enumerate(half_kernel_seq):
            condition = 1
            while condition:
                except_kernel_section = np.random.choice([1, 2, 3, 4],
                                    p=[0.25, 0.25, 0.25, 0.25],size=[1, except_kernel_len])     # size = np.ndarray(1, except_kernel_len)
                # kernel_seq[:-self.kernel_len] = except_kernel_section
                kernel_seq[:except_kernel_len] = except_kernel_section
                aligment_seq = kernel_seq.reshape(1, self.default_length)
                condition,percent_base_bool,bool_3ATCG,CG_percent_bool,meltTm_bool,energyG_seq_bool,energyG_seq_rev_bool,percent_differ_bool,_,_ = self.singleShortMeet(aligment_seq, self.default_length)
        return half_kernel_seq



    # Distribute core sequences according to symmetry rules.
    def allocateInitSeq(self):
        short_seq = np.zeros([self.default_num, self.default_length], dtype=int)
        kernel_seq = self.getInitKernelSeq()
        for i, seq in enumerate(kernel_seq):
            short_seq[i][-self.kernel_len:] = seq
            seq_array = np.array(seq).reshape(1, self.kernel_len)
            other_seq, other_seq_rev = self.getAnotherSeq(seq_array)
            if self.default_num % 2 == 1 and i == len(kernel_seq) - 1:
                break
            pair_rule = eval('self.pair_rule_' + str(self.default_num))
            short_seq[(pair_rule[i][-1] + 1) // 2][-self.kernel_len:] = other_seq
        return short_seq

    # Initialize independent core sequences.
    def getInitKernelSeq(self):
        kernel_seq = [[]] * math.ceil(self.default_num / 2)
        for i in range(len(kernel_seq)):
            bool_3ATCG = True
            while bool_3ATCG:
                random_gap = random.uniform(self.kernel_CG_percent[0], self.kernel_CG_percent[1])
                CG_amount = math.ceil((random_gap/100) * self.kernel_len)
                CG_section = np.random.choice([3, 4], size=[1, CG_amount])
                AT_section = np.random.choice([1, 2], size=[1, self.kernel_len - CG_amount])
                hstack_kernel = np.hstack((AT_section[0], CG_section[0]))
                random.shuffle(hstack_kernel)
                hstack_kernel = hstack_kernel.reshape(1, self.kernel_len)
                bool_3ATCG = True if 1 in self.none3ATCG(hstack_kernel) else False
            kernel_seq[i] = hstack_kernel[0].tolist()
        return kernel_seq


class GainResult(BaseFunction):

    def __init__(self, init_comp_seq,my_model):
        super().__init__()
        self.init_comp_seq = init_comp_seq
        self.log=[]
        self.counter=0

        self.predictor=hairpin_predict(my_model)


    def startOptimalAlgrithm(self):
        need_potimal_seq = self.init_comp_seq
        self.log.append(need_potimal_seq)
        be_seq_score_matrix, be_seq_score_matrix_dict = \
            GetScoreMatrix(need_potimal_seq).idtScoreMatrix()


        better_sequence, restart_condition,sum_G_energy_list,meltTm_rev_list = self.replaceGoalRegion(
            need_potimal_seq, be_seq_score_matrix, be_seq_score_matrix_dict
        )
        if restart_condition == 1:
            return need_potimal_seq, be_seq_score_matrix, be_seq_score_matrix_dict, restart_condition
        # Simulated annealing.
        while self.start_temperature > self.stop_temperature :
            self.counter +=1
            r_seq_score_matrix, r_seq_score_matrix_dict = \
                        GetScoreMatrix(better_sequence).idtScoreMatrix()
            if (np.sum(r_seq_score_matrix) >= np.sum(be_seq_score_matrix)) or \
                        ((math.exp((np.sum(r_seq_score_matrix) - np.sum(be_seq_score_matrix)) /\
                        self.start_temperature) >= random.random()) and \
                        np.sum(r_seq_score_matrix) >= np.sum(be_seq_score_matrix) *\
                         (1 + self.temperature_raise)) :  
                need_potimal_seq = better_sequence
                self.log.append(better_sequence)
                be_seq_score_matrix = r_seq_score_matrix
                be_seq_score_matrix_dict = r_seq_score_matrix_dict
            else :
                pass

            better_sequence, restart_condition,sum_G_energy_list,meltTm_rev_list = self.replaceGoalRegion(
                need_potimal_seq, be_seq_score_matrix, be_seq_score_matrix_dict
            )
            if restart_condition == 1:
                return need_potimal_seq, be_seq_score_matrix, be_seq_score_matrix_dict, restart_condition
            self.start_temperature = self.start_temperature * self.temperature_decay
        return need_potimal_seq, be_seq_score_matrix,be_seq_score_matrix_dict,restart_condition,sum_G_energy_list,meltTm_rev_list

class hairpin_predict(BaseFunction):
    def __init__(self,my_model):
        super().__init__()
        self.my_model=my_model
        self.device=0
        self.a = 0.0  # Weight of the bulge-loop feature x_i in Eq. (5).
        self.b = 0.0  # Weight of the stem-region feature y_i in Eq. (5).
    def narry_to_seq(self,seq):
        # Map numeric codes to nucleotide symbols.
        mapping = {1: 'A', 2: 'T', 3: 'C', 4: 'G'}
        converted_data = np.vectorize(mapping.get)(seq)
        sequences = ["".join(row) for row in converted_data]
        return sequences

    def seq_to_narry(self, sequences):
        # Map nucleotide symbols to numeric codes.
        mapping = {'A': 1, 'T': 2, 'C': 3, 'G': 4}
        converted_data = np.array([[mapping[base] for base in seq] for seq in sequences])
        return converted_data

    def predict(self,dna_list):
        """Predict secondary structures for a list of DNA sequences."""
        dataset = DNAStructureDataset(dna_list)
        ts0 = DataLoader(dataset, batch_size=1024, shuffle=False)

        evaluation_engine = Engine(lambda engine, batch: self.inference(engine, batch, self.my_model))
        logging.getLogger("ignite.engine.engine.Engine").setLevel(logging.WARNING)
        state = evaluation_engine.run(iter(ts0), max_epochs=1)
        return state.output

    def inference(self,engine, batch, my_model):
        with torch.no_grad():
            seq_batch = batch["seq"]
            X_batch, data_seq_batch = zip(*[seq_to_rnaindex_and_onehot(seq) for seq in seq_batch])
            one_d_batch, twod_data_batch = zip(*[prepare_input_for_ernierna(X[0], X.shape[1] - 2) for X in X_batch])
            data_seq_batch = torch.stack(data_seq_batch).to(self.device)

            one_d_batch = torch.stack(one_d_batch).to(self.device)
            twod_data_batch = torch.stack(twod_data_batch).to(self.device)
            twod_data_batch = twod_data_batch.squeeze(1)
            one_d_batch = one_d_batch.squeeze(1)
            data_seq_batch = data_seq_batch.squeeze(1)

            fine_pred_ss_batch = my_model(one_d_batch, twod_data_batch)
            pair_attn_batch = fine_pred_ss_batch.unsqueeze(0)
            pair_attn_batch = pair_attn_batch.squeeze(2)

            post_pair_batch = post_process(pair_attn_batch, data_seq_batch, 0.01, 0.1,100, 1.6, True, 1.5).squeeze(0)
            post_pair_attn_batch = conflict_sort(post_pair_batch, postprocess_sort)
            post_pair_attn_batch = conflict_sort(post_pair_attn_batch, adjust_contact_matrix)
            post_pair_attn_batch = torch.stack(post_pair_attn_batch, dim=0)

            fine_tuned_pred_batch = (post_pair_attn_batch > 0.5).float().cpu()

            results = []
            for seq, fine_tuned_pred in zip(seq_batch, fine_tuned_pred_batch):
                reverse_mapping = {'A': 1, 'U': 2, 'C': 3, 'G': 4}
                seq_numbers = np.array([reverse_mapping[base] for base in seq])
                fine_tuned_pred=constraint_internal(fine_tuned_pred)
                results_dict, dot = DNAProcessor(fine_tuned_pred, seq_numbers, seq).identify_structure()
                sequence_id = str(seq)
                sequence_id = sequence_id.replace("U", "T")
                results_dict['seq'] = sequence_id
                results_dict['dot'] = dot
                results.append(results_dict)

            return results
    def lns_components(self, results):
        """
        Calculate min(h_i^S) + a*x_i + b*y_i for every strand.

        Here x_i is the number of predicted bulge loops and y_i is the number
        of predicted stem base pairs. The study uses a = b = 0, so these two
        features are quantified but do not affect candidate ranking. A
        hairpin-free strand receives its sequence length as the loop term,
        which ranks it above any realizable hairpin-loop size.
        """
        components = []
        fallback_length = (
            len(self.default_head)
            + self.default_length * 2
            + self.linker_len
        )
        for result in results:
            loop_sizes = [
                end - start - 1
                for start, end in result.get("Hairpin loop", [])
            ]
            sequence_length = len(result.get("seq", "")) or fallback_length
            loop_term = min(loop_sizes) if loop_sizes else sequence_length
            x_i = float(len(result.get("Bulge loop", [])))
            y_i = float(result.get("dot", "").count("("))
            components.append(
                loop_term + self.a * x_i + self.b * y_i
            )
        return components

    def calculate_lns(self, results):
        """
        Calculate LNS = sum_i(min(h_i^S) + a*x_i + b*y_i) from Eq. (5).
        """
        if len(results) != self.default_num:
            raise ValueError(
                "One LNS score requires exactly "
                f"{self.default_num} predicted structures; got {len(results)}."
            )
        return float(sum(self.lns_components(results)))

    def hairpin_replace(self, sequence_array):
        """
        Evaluate single-nucleotide mutants and return the set with maximum LNS.

        The strand with the smallest min(h_i^S) contribution is mutated because
        it contains the most stable predicted hairpin. The head and linker are
        kept unchanged, and target-pair complementarity is propagated after
        each point mutation. The unmutated input is included as a candidate so
        that LNS cannot decrease.
        """
        sequence_strings = self.narry_to_seq(sequence_array)
        current_results = self.predict(sequence_strings)
        target_strand = int(np.argmin(self.lns_components(current_results)))

        candidate_sets = [sequence_array.copy()]
        bases = ("A", "C", "G", "T")
        head_end = len(self.default_head)
        linker_start = head_end + self.default_length
        linker_end = linker_start + self.linker_len

        for position, original_base in enumerate(sequence_strings[target_strand]):
            if position < head_end or linker_start <= position < linker_end:
                continue
            for new_base in bases:
                if new_base == original_base:
                    continue
                candidate_sets.append(
                    self.replace_base(
                        sequence_strings,
                        target_strand,
                        position,
                        new_base,
                    )
                )

        flattened_sequences = []
        for candidate in candidate_sets:
            flattened_sequences.extend(self.narry_to_seq(candidate))

        predicted_structures = self.predict(flattened_sequences)
        expected_count = len(candidate_sets) * self.default_num
        if len(predicted_structures) != expected_count:
            raise RuntimeError(
                "DLM returned an unexpected number of structures: "
                f"expected {expected_count}, got {len(predicted_structures)}."
            )

        lns_scores = []
        for index in range(len(candidate_sets)):
            start = index * self.default_num
            end = start + self.default_num
            lns_scores.append(
                self.calculate_lns(predicted_structures[start:end])
            )

        best_index = int(np.argmax(lns_scores))
        return candidate_sets[best_index]

    def replace_base(
        self,
        sequence_strings,
        target_strand,
        position,
        new_base,
    ):
        """
        Apply one nucleotide substitution and restore target complementarity.
        """
        mutated_strings = list(sequence_strings)
        mutated_strand = list(mutated_strings[target_strand])
        mutated_strand[position] = new_base
        mutated_strings[target_strand] = "".join(mutated_strand)

        sequence_array = self.seq_to_narry(mutated_strings)
        _, reverse_complement = self.getAnotherSeq(
            sequence_array[target_strand].reshape(1, sequence_array.shape[1])
        )

        five_prime_region = reverse_complement[0][
            self.default_length + self.linker_len:
            self.default_length * 2 + self.linker_len
        ]
        three_prime_region = reverse_complement[0][:self.default_length]
        three_prime_strand = (
            target_strand + self.default_num + 1
        ) % self.default_num
        five_prime_strand = (
            target_strand + self.default_num - 1
        ) % self.default_num

        sequence_array[
            five_prime_strand, -self.default_length:
        ] = five_prime_region
        sequence_array[
            three_prime_strand,
            len(self.default_head):
            len(self.default_head) + self.default_length,
        ] = three_prime_region
        return sequence_array
