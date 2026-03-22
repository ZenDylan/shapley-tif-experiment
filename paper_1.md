# TOWARDS UNDERSTANDING VALUABLE PREFERENCE DATA FOR LARGE LANGUAGE MODEL ALIGNMENT

Zizhuo Zhang $^{1*}$ Qizhou Wang $^{1}$ Shanshan Ye $^{2\dagger}$ Jianing Zhu $^{1}$ Jiangchao Yao $^{3}$ Bo Han $^{1,5\dagger}$ Masashi Sugiyama $^{4,5}$

$^{1}$ TMLR Group, Department of Computer Science, Hong Kong Baptist University   
$^{2}$ University of Technology Sydney ${ }^{3}$ CMIC, Shanghai Jiao Tong University   
$^{4}$ The University of Tokyo ${ }^{5}$ RIKEN Center for Advanced Intelligence Project {cszzzhang, csqzwang, csjnzhu, bhanml}@comp.hkbu.edu.hk shanshan.ye@student.uts.edu.au, Sunarker@sjtu.edu.cn sugi@k.u-tokyo.ac.jp

# ABSTRACT

Large language model (LLM) alignment is typically achieved through learning from human preference comparisons, making the quality of preference data critical to its success. Existing studies often pre-process raw training datasets to identify valuable preference pairs using external reward models or off-the-shelf LLMs, achieving improved overall performance but rarely examining whether individual, selected data point is genuinely beneficial. We assess data quality through individual influence on validation data using our newly proposed truncated influence function (TIF), which mitigates the over-scoring present in traditional measures and reveals that preference data quality is inherently a property of the model. In other words, a data pair that benefits one model may harm another. This leaves the need to improve the preference data selection approaches to be adapting to specific models. To this end, we introduce two candidate scoring functions (SFs) that are computationally simpler than TIF and positively correlated with it. They are also model dependent and can serve as potential indicators of individual data quality for preference data selection. Furthermore, we observe that these SFs inherently exhibit errors when compared to TIF. To this end, we combine them to offset their diverse error sources, resulting in a simple yet effective data selection rule that enables the models to achieve a more precise selection of valuable preference data. We conduct experiments across diverse alignment benchmarks and various LLM families, with results demonstrating that better alignment performance can be achieved using less data, showing the generality of our findings and new methods. Our code is publicly available at https://github.com/tmlr-group/TIF_LossDiff-IRM.

# 1 INTRODUCTION

Reinforcement learning with human feedback (RLHF) has emerged as a dominant fine-tuning paradigm for aligning large language models (LLMs) with human preferences (Bai et al., 2022b; Wang et al., 2025b). Whether through training explicit reward models (Lambert et al., 2024) or optimizing policy with implicit rewards (Rafailov et al., 2023), the success of RLHF hinges heavily on the availability of high-quality preference data. Previous works (Shen et al., 2024; Pattnaik et al., 2024; Morimura et al., 2024; Deng et al., 2025; Chen et al., 2024) typically leverage external reward models or off-the-shelf LLMs to filter raw data, treating selected data as reliable sources for training their models or releasing them for open-source use (Cui et al., 2023; Bai et al., 2022a). This pre-processing paradigm dominates the RLHF community to improve data quality, contributing remarkably to the success of many publicly available LLMs such as Llama (Vavekanand & Sam, 2024), Qwen (Yang et al., 2025) and DeepSeek (Guo et al., 2025).

However, such pre-processing implicitly assumes that quality is an intrinsic property of data themselves: regardless of training configurations or models, certain data are consistently presumed to be more valuable for alignment than others. Therefore, a seemingly more realistic perspective is that the data quality is also a property of the model (Grosse et al., 2023; Xia et al., 2024). That is to say, some data points may be beneficial for certain models or configurations while being detrimental at others. We validate this new assumption as more reasonable based on the influence function (IF) (Koh & Liang, 2017), which quantifies the impact of each training data point on validation performance, thereby reflecting data quality. Nevertheless, we observe that the influence scores may overfit to the validation data, an issue that is particularly severe for open-world models like LLMs. To address this, we propose and verify a simple modification to the original IF, namely truncated influence function (TIF), which is shown to be more reliable for preference data selection and results in better overall performance. Using TIF, we verify that data quality is model-dependent, varying across different models, with some data points proving beneficial for certain models yet harmful at others.

Our above analysis suggests a reasonable yet seldom-discussed viewpoint: preference data selection should be performed for specific models and explicitly related to the training process. Although TIF provides a reliable and effective measure of data quality, its high computational cost on gradients limits its direct application for large-scale LLMs (Kwon et al., 2024). To address this, we introduce two simpler scoring functions (SFs) with lower computational costs yet sufficient potential to approximate TIF-loss difference (LossDiff) and implicit reward margin (IRM)—that are positively correlated with TIF yet require only forward passes. Considering that a single SF may exhibit specific errors relative to TIF, a combination indicator LossDiff-IRM is proposed to mitigate such errors, as their distinct bias sources may offset one another. Empirically, LossDiff-IRM achieves an average WinRate improvement of $+13.58\%$ over full-data training while using only $50\% -64\%$ of the data, across multiple LLM families, benchmarks, and alignment methods.

# 2 PRELIMINARY

To begin, we formalize pairwise preference data and introduce Direct Preference Optimization (DPO) as the base preference optimization approach used in our analysis and experiments, and then briefly review prior work on preference data selection.

Pairwise Preference Data. Pairwise preference dataset, denoted as $\mathcal{D} = \{d_i = (x^{(i)},y_w^{(i)},y_l^{(i)})\}_{i = 1}^N$ is annotated by humans to reflect real human preference. Each pair consists of a prompt $x$ and a pair of responses: the chosen response $y_{w}$ and the rejected response $y_{l}$ , which means that the human annotator prefers the chosen response rather than the rejected one, denoted as $y_{w}\succ y_{l}$ .

Direct Preference Alignment. Traditional RLHF (Bai et al., 2022b) often follows a two-stage pipeline: first training a reward model on preference data, and then optimizing the policy LLM using reinforcement learning (RL) algorithm such as PPO (Schulman et al., 2017). The two-stage RLHF is relatively complicated and resource-intensive. Recently, many studies (Rafailov et al., 2023; Azar et al., 2024; Zhao et al., 2023; Meng et al., 2024; Wu et al., 2024b;a) have tried to bypass the need for an explicit reward model and RL learning, to directly optimize the policy model from preference data. Among them, DPO (Rafailov et al., 2023) is a milestone work that derives the optimal policy and substitutes it into the Bradley-Terry (BT) model (Bradley & Terry, 1952), which yields its objective:

$$
\mathcal {L} _ {\mathrm {D P O}} (\theta ; \mathcal {D}) = - \mathbb {E} _ {(x, y _ {w}, y _ {l}) \in \mathcal {D}} \left[ \log \sigma \left(\beta \log \frac {\pi_ {\theta} (y _ {w} | x)}{\pi_ {\mathrm {r e f}} (y _ {w} | x)} - \beta \log \frac {\pi_ {\theta} (y _ {l} | x)}{\pi_ {\mathrm {r e f}} (y _ {l} | x)}\right) \right], \tag {1}
$$

where $\beta > 0$ controls the strength of the KL penalty between $\pi_{\theta}$ and $\pi_{\mathrm{ref}}$ , and $\sigma$ is the sigmoid function. According to the derivation of DPO loss (Rafailov et al., 2023), the term inside the sigmoid can be interpreted as an implicit reward margin (IRM) between the chosen and rejected responses:

$$
\mathbf {I R M} _ {\theta} (d) = \beta \log \frac {\pi_ {\theta} (y _ {w} | x)}{\pi_ {\mathrm {r e f}} (y _ {w} | x)} - \beta \log \frac {\pi_ {\theta} (y _ {l} | x)}{\pi_ {\mathrm {r e f}} (y _ {l} | x)}. \tag {2}
$$

This reward margin serves as an important indicator monitored during training to track how well the model differentiates the chosen response from the rejected one. For an individual data pair, the margin is negatively correlated with the DPO loss: larger margins correspond to lower loss values. Intuitively, the DPO adopts a contrastive-like structure that directly trains the policy LLM on preference pairs by

encouraging a larger relative reward margin for the chosen response over the rejected one. The other alignment method SLiC (Zhao et al., 2023) used in this work is introduced in Appendix B.1.

Preference Data Quality. Given annotator subjectivity and the open nature of the concept of preference, manually annotated preference data can be imperfect or noisy. Existing studies adopt multiple data processing strategies: Morimura et al. (2024) and Deng et al. (2025) filter out low-quality preference pairs based on external reward models. Pattnaik et al. (2024) organizes the preference data in a curriculum based on metrics such as GPT-4 score, external reward score, or log probability. Muldrew et al. (2024) and Shen et al. (2025) introduce active learning to improve data quality and annotation efficiency. Overall, these approaches mainly rely on external signals (e.g., GPT or reward model scores, or active human labeling) and implicitly view preference data quality as a property of the data itself, while overlooking the role of models, training configurations, and optimization objectives in shaping utility of preference data. Detailed related work refers to Appendix A.2.

# 3 ANALYSIS: TRUNCATED INFLUENCE FUNCTION (TIF)

Building upon influence function (IF), this section takes a model-centric perspective to investigate what kind of preference data truly valuable for model alignment.

# 3.1 INFLUENCE FUNCTION

To quantify the quality of a data sample $d \in \mathcal{D}_{\mathrm{train}}$ , a classical idea is to measure its leave-one-out (LOO) (Evgeniou et al., 2004; Elisseeff et al., 2003) effect, which assesses the change in validation performance when the model is trained with versus without the data sample $d$ :

$$
\operatorname {L O O} \operatorname {E f f e c t} (d) = v \left(\theta_ {\mathcal {D} _ {\text {t r a i n}}}; \mathcal {D} _ {\text {v a l}}\right) - v \left(\theta_ {\mathcal {D} _ {\text {t r a i n}} \backslash \{d \}}; \mathcal {D} _ {\text {v a l}}\right), \tag {3}
$$

where $v(\cdot)$ denotes a measurement to evaluate the model $\pi_{\theta}$ , and $\theta_{\mathcal{D}}$ denotes the model trained on the dataset $\mathcal{D}$ . Intuitively, computing the exact LOO effect requires training $|\mathcal{D}_{\mathrm{train}}| + 1$ separate models, which is infeasible in practice. To avoid repetitive retraining the model, influence function (IF) (Koh & Liang, 2017) provides a first-order Taylor approximation of the LOO effect using a gradient-based metric at the current parameters:

$$
\begin{array}{l} \operatorname {I F} (d; \pi_ {\theta}; \mathcal {D} _ {\mathrm {v a l}}) = \nabla_ {\theta} \mathcal {L} (\theta ; \mathcal {D} _ {\mathrm {v a l}}) ^ {\top} H _ {\theta} ^ {- 1} \nabla_ {\theta} \ell (\theta ; d) \approx \nabla_ {\theta} \mathcal {L} (\theta ; \mathcal {D} _ {\mathrm {v a l}}) ^ {\top} \nabla_ {\theta} \ell (\theta ; d) (4) \\ = \left(\frac {1}{\left| \mathcal {D} _ {\text {v a l}} \right|} \sum_ {i = 1} ^ {\left| \mathcal {D} _ {\text {v a l}} \right|} \nabla_ {\theta} \ell \left(\theta ; d _ {\text {v a l}} ^ {(i)}\right)\right) ^ {\top} \nabla_ {\theta} \ell (\theta ; d), (5) \\ \end{array}
$$

where $\ell(\theta; d)$ is the training loss for the data $d$ , and $H_{\theta} := \nabla_{\theta}^{2}\mathcal{L}(\theta; \mathcal{D}_{\mathrm{train}})$ is the Hessian matrix (Hampel, 1974) of the total training loss with respect to model parameters $\theta$ . In practice, computing and inverting the Hessian matrix is often computationally intractable, especially for a large-scale model. A common approach is to approximate the Hessian $H_{\theta}$ as the identity matrix by assuming that the loss landscape is locally isotropic near $\theta$ (Koh & Liang, 2017; Wang et al., 2025a; Xia et al., 2024). This simplification reduces the IF to a dot product between the gradient of the training data $d$ and the expected gradient of the validation set. Intuitively, a higher IF means the training gradient better aligns with the validation gradient, suggesting the data is more beneficial for generalization.

Instantiation to DPO Loss. By taking the DPO loss in Eq. (1) into the IF formulation in Eq. (4), we instantiate the IF under DPO objective for a give preference pair $d = (x, y_w, y_l)$ :

$$
\mathrm{IF}_{\mathrm{DPO}}(d;\pi_{\theta};\mathcal{D}_{\mathrm{val}}):= \beta (1 - \sigma (\Delta_{\theta}))\\ \left\langle \underbrace{\frac{\beta}{|\mathcal{D}_{\mathrm{val}}|}\sum_{i}\Bigl(1 - \sigma(\Delta_{\theta}^{(i)})\Bigr)\left(g_{w}^{(i)} - g_{l}^{(i)}\right)}_{\substack{\text{preference generalization direction}\\ \text{w.r.t. validation set}}},\underbrace{g_{w} - g_{l}}_{\substack{\text{current preference}\\ \text{pair direction}}}\right\rangle ,
$$

(6)

where $g_{*} = \nabla_{\theta}\log \pi_{\theta}(y_{*}|x)$ denotes the gradient of the log-likelihood for response $y_{*}\in \{y_w,y_l\}$ , and $\Delta_{\theta} = \beta \log \frac{\pi_{\theta}(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)} -\beta \log \frac{\pi_{\theta}(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}$ is the reward difference term in the DPO loss. Unlike IF under pointwise objectives, which assesses the gradient consistency of a given data point with validation set (Koh & Liang, 2017; Wang et al., 2025a), the DPO-based IF focuses on the gradient

![](images/13ba171b8a5d94d41cdf66a446a211da5e7d9020bc19006c242bd66f40c9a33e.jpg)

![](images/7ba5a36eeff95b8710a94e21d31a146c428fa1ab8a1cb1347b079fe5e8b8294c.jpg)

![](images/e43e45b86659c5cb5ab7e7f16fb8c7bc8f454fad123e8da474229e560a4c62a4.jpg)

![](images/fdb0adb794d3543ef05ebada94c761443394abddd48243b208c0600a548e7581.jpg)

![](images/52e5dfe45e377eaf64f43ea84db5093cdf2e425f163285182f9042e5f32f89dd.jpg)

![](images/666fc02b05cfd0409d9bdf55bb09ec1a1731ef91a0cb5aeddfd83b76641228fd.jpg)  
Figure 1: Analysis of IF-based data partition on the Qwen3-0.6B-Base and Llama-3.2-1B. From Left to Right: Training DPO loss, evaluation DPO loss and evaluation reward margin. Subsets of {small, medium, large} are denoted by {blue, orange, green}, respectively, while different line styles indicate IF values computed using different epoch checkpoints. More analysis refers to Appendix C.1.

difference consistency, i.e., $g_w - g_l$ , with the validation preferences, thereby serving as a proxy to assess quality of a preference pair $d$ . Vanilla IF implicitly assumes the validation set is an oracle of generalization, thereby equating high-IF data with high quality. However, under this assumption, IF may overfit to the specific validation set. The instantiation to SLiC loss is provided in Appendix B.1.

# 3.2 ANALYSIS: TRUNCATED INFLUENCE FUNCTION (TIF)

Since preference alignment is open-ended and a fully reliable validation set is hard to obtain, we propose the Truncated Influence Function (TIF) by partitioning data into three regions for analysis.

Analytical Setup. We randomly sample a probing set $\mathcal{D}^{\mathrm{prob}} = \{\mathcal{D}_{\mathrm{train}}^{\mathrm{prob}}, \mathcal{D}_{\mathrm{val}}^{\mathrm{prob}}, \mathcal{D}_{\mathrm{test}}^{\mathrm{prob}}\}$ from UltraFeedback (Cui et al., 2023), containing 5,000, 3,000, 300 preference pairs for training, validation, and testing, respectively. Qwen3-0.6B-Base (Yang et al., 2025) and Llama-3.2-1B (Vavekanand & Sam, 2024) are adopted as backbone models. Both models are first trained with supervised fine-tuning (SFT) on UltraChat-200K (Ding et al., 2023), followed by five epochs of DPO on $\mathcal{D}_{\mathrm{train}}^{\mathrm{prob}}$ . At each epoch DPO checkpoint, we compute the IF values of all training pairs using Eq. (5) with respect to $\mathcal{D}_{\mathrm{val}}^{\mathrm{prob}}$ and partition them into three equally sized subsets (small-, medium-, and large-IF). Each subset is then used to continue DPO training from the checkpoint, while we monitor the evaluation DPO loss and reward margin on $\mathcal{D}_{\mathrm{test}}^{\mathrm{prob}}$ to examine which type of data is more beneficial for alignment training.

Figure 1 reports the training dynamics on Qwen3-0.6B-Base and Llama-3.2-1B with different IF-based partitions. Across both models, we observe several similar phenomena as follows:

- Small-IF data: Training loss decreases as expected, but evaluation loss increases while the evaluation reward margin falls below zero. This indicates that small-IF pairs are largely uninformative and of low quality, with a high likelihood of being noisy or ambiguous. Learning from such data not only fails to help the model distinguish chosen from rejected responses but may also mislead it, thereby harming alignment training and preference generalization.   
- Large-IF data: Evaluation loss initially decreases but later rises, while the evaluation reward margin continues to increase. This mismatch between loss and margin trajectories is counterintuitive, since DPO loss and reward margin are normally negatively correlated at the per-sample level. The phenomenon indicates overfitting: training on large-IF data enlarges the margins of a small subset of pairs while reducing the margins of many other pairs. Owing to the sigmoid saturation, overly large margins contribute little to the loss, whereas the diminished margins of the majority dominate it, ultimately causing the model to overfit to a narrow portion of preference pairs.

Table 1: Computational time and throughput rate analysis on probing set by Qwen3-0.6B-Base and Llama-3.2-1B using one H100-80GB GPU. Top: Exact IF, consisting of the validation-gradient computation and the per-pair IF inner-product computation. Bottom: LossDiff-IRM, consisting of one forward on the training model and one forward on a validation-aligned auxiliary model.   
Table 2: Overlap Coefficient analysis to assess the overlap of two selected sets.   

<table><tr><td></td><td colspan="3">Computational Time</td><td colspan="2">Throughput Rate (pair/sec)</td></tr><tr><td>IF Computation</td><td>Val Gradient</td><td>IF</td><td>Total</td><td>Val Gradient</td><td>IF</td></tr><tr><td>Qwen3-0.6B-Base</td><td>1 h 17 m 31 s</td><td>1 h 59 m 45 s</td><td>3 h 17 m 16 s</td><td>1.55</td><td>1.44</td></tr><tr><td>Llama-3.2-1B</td><td>3 h 55 m 32 s</td><td>6 h 02 m 37 s</td><td>9 h 58 m 09 s</td><td>4.71</td><td>4.35</td></tr><tr><td>LossDiff-IRM Computation</td><td>Training Forward</td><td>Val Forward</td><td>Total</td><td>Training Forward</td><td>Val Forward</td></tr><tr><td>Qwen3-0.6B-Base</td><td>1 min 5 s</td><td>59 s</td><td>2 m 4 s</td><td>76.92</td><td>84.74</td></tr><tr><td>Llama-3.2-1B</td><td>2 m 32 s</td><td>2 m 27 s</td><td>4 m 59 s</td><td>32.86</td><td>33.80</td></tr></table>

<table><tr><td>Overlap Coefficient</td><td colspan="2">LossDiff vs. IF</td><td colspan="2">IRM vs. IF</td><td colspan="2">LossDiff-IRM vs. IF</td></tr><tr><td>Models</td><td>Epoch 1 ckpt</td><td>Epoch 2 ckpt</td><td>Epoch 1 ckpt</td><td>Epoch 2 ckpt</td><td>Epoch 1 ckpt</td><td>Epoch 2 ckpt</td></tr><tr><td>Qwen3-0.6B-Base</td><td>0.6953</td><td>0.6639</td><td>0.6883</td><td>0.6470</td><td>0.7820</td><td>0.7257</td></tr><tr><td>Llama-3.2-1B</td><td>0.6687</td><td>0.6582</td><td>0.6969</td><td>0.6025</td><td>0.7657</td><td>0.6963</td></tr></table>

- Medium-IF data: As training loss decreases, evaluation loss steadily decreases while reward margin increases, which aligns well with the intended learning dynamics of the DPO objective: improving the model ability to distinguish human-preferred (chosen) responses from rejected ones. This demonstrates that medium-IF preference pairs are high-quality data, providing the most effective and stable signal for alignment training and fostering better preference generalization.

Overall, these findings differ from vanilla IF in traditional classification, where high-IF data is typically regarded as the most valuable. In preference alignment, however, the most valuable data are the medium-IF preference pairs. This counter-intuitive finding is nonetheless reasonable: preference alignment is an open-ended task in which the chosen-rejected annotations inherently affected by annotator subjectivity, making the validation gradient an imperfect proxy for reflecting the real human preference direction. As a result, data with both extremely small and extremely large IF values is low-quality, which provide little useful signal for alignment training. Therefore, we propose the Truncated Influence Function (TIF), which offers a more robust criterion for assessing preference data quality in LLM alignment training:

$$
\operatorname {T I F} (d; \pi_ {\theta}; \mathcal {D} _ {\text {v a l}}) = \mathbb {I} [ \delta_ {\text {s m a l l}} <   \operatorname {I F} (d; \pi_ {\theta}; \mathcal {D} _ {\text {v a l}}) <   \delta_ {\text {l a r g e}} ], \tag {7}
$$

where $\delta_{\mathrm{small}}$ and $\delta_{\mathrm{large}}$ denote threshold percentiles that specify the boundaries of IF values. It can be observed that the criterion of TIF depends on the current model $\pi_{\theta}$ , which suggests that the identification of valuable preference pairs is inherently model-dependent.

# 4 METHODOLOGY: LOSSDIFF-IRM DATA SELECTION

Although TIF provides a principled criterion for assessing the value of preference data, its computation requires gradients on both the training and validation sets, which becomes prohibitive in the large-scale model and dataset regime. As reported in the top of Table 1, computing exact IF on a probing set of 5,000 pairs for a small Llama-3.2-1B model still takes about 10 hours, which is already prohibitively slow. This computational cost makes TIF impractical as a per-sample scoring function for preference data selection in alignment training at scale.

# 4.1 APPROXIMATION PROXY OF TIF

To address this challenge, we introduce lightweight, model-dependent indicators that require only forward passes yet track TIF well. Concretely, we use two approximation proxies that are positively correlated with IF at the per-pair level for efficient preference data selection as follows:

Validation-based scoring function: Loss Difference (LossDiff). To bypass costly gradient computations, we introduce an auxiliary model that is aligned on the validation set and approximate IF by the loss difference between the current model and this auxiliary model. Specifically, for each preference pair, we define its loss difference as follows:

$$
\operatorname {L o s s D i f f} (d; \pi_ {\theta}, \pi_ {\theta_ {\mathrm {v a l}}}) = \ell (\theta ; d) - \ell (\theta_ {\mathrm {v a l}}; d), \tag {8}
$$

![](images/b3cf6987ddd745d35e030ac8c42ae9503ccf88b4be925af2d9f1347f9428b3ea.jpg)

![](images/674de3c09b80c5d9980bf83b7a9d5aebd0cc058bd84b88284eff9579c99fb253.jpg)

![](images/ca2e616830a9af90645695e40d7997a82abdc8f14b279d969eec14f27404da18.jpg)

![](images/74e02a6094044617e4531dc58329c0db512e256ab8759c67ac8392761e355113.jpg)

![](images/f4d0ca4240b3f28763d5a71dbec2cb726429ad42b807459ddb82ca675ddb4647.jpg)

![](images/86d2ab6d3bf106d5fc1a51c608c2577a7a73307b37abf3e04836306c5b1b35e4.jpg)

![](images/cfb908b54a34a84fc2aaffb9de9ab94c2c77c8b5ecd8ae7e157cbddde87c5ba4.jpg)

![](images/558fa341211a17378ff9e0233ce817b7bc8976c72957e9e84067dce2b9474477.jpg)  
Figure 2: Correlation analysis on Qwen3-0.6B-Base and Llama-3.2-1B. Top: correlation between loss difference (LossDiff) and IF. Bottom: correlation between implicit reward margin (IRM) and IF.

where $\pi_{\theta_{\mathrm{val}}}$ is the auxiliary model aligned on validation set. An intuitive understanding is that a larger value indicates that moving from $\theta$ toward $\theta_{\mathrm{val}}$ reduces the loss on $d$ , which is consistent with the direction favored by the validation objective. We formally demonstrate that the LossDiff has a positive correlation with the IF in Appendix B.2. Empirically, the top panel of Figure 2 shows strong Pearson (Cohen et al., 2009) and Spearman (Hauke & Kossowski, 2011) correlations (e.g., $r = 0.77$ , $\rho = 0.80$ on Qwen-0.6B-Base). Notably, this proxy requires only two forward passes per pair without backpropagation and remains tied to the validation set by construction.

Validation-free scoring function: Implicit Reward Margin (IRM). Empirically, we find that the IRM defined in Eq. (2) exhibits a strong positive correlation with IF at the per-pair level. As illustrated in the bottom panel of Figure 2, the Pearson and Spearman correlations between IRM and IF reach $r = 0.67$ and $\rho = 0.66$ on Llama-3.1-1B, respectively. Intuitively, IRM measures how strongly the current model $\pi_{\theta}$ prefers the chosen response over the rejected response relative to a reference, and thus reflects the model-perceived difficulty of a preference pair. When training on a pair, the update mainly pushes the policy to enlarge that pair's margin; the validation objective is doing the same at the validation distribution level. Consequently, pairs with larger positive IRM tend to produce updates that are more consistent with the validation objective and thus yield larger IF. Moreover, IRM is a validation-free scoring function and requires only forward computation from $\pi_{\theta}$ .

From the Pearson and Spearman correlations, we also observe that the validation-based LossDiff correlates higher with IF than the validation-free IRM. This is expected, as LossDiff explicitly leverages a validation-aligned auxiliary model, with the validation set serving as a reference direction for human preference. In contrast, IRM relies solely on the internal signals of current model, which makes it more lightweight but also less anchored. More analysis is provided in Appendix C.2.

# 4.2 LOSSDIFF-IRM PREFERENCE DATA SELECTION

Using scoring function of either LossDiff or IRM alone may introduce method-specific errors. To offset the diverse errors, we propose a combined indicator: LossDiff-IRM, which selects data falling within the intersection of the medium percentile ranges defined by LossDiff and IRM. Specifically, LossDiff-IRM selects a preference pair $d$ if and only if

$$
\begin{array}{l} \operatorname {L o s s D i f f} - \operatorname {I R M} (d; \pi_ {\theta}; \mathcal {D} _ {\text {v a l}}) = \mathbb {I} \left[ \xi_ {\text {s m a l l}} <   \operatorname {L o s s D i f f} (d; \pi_ {\theta}; \mathcal {D} _ {\text {v a l}}) <   \xi_ {\text {l a r g e}} \right] \\ \begin{array}{l} \mathbb {I} [ \zeta_ {\text {s m a l l}} <   \operatorname {L o s s D i f f} (d, \pi_ {\theta}, D _ {\text {v a l}}) <   \zeta_ {\text {l a r g e}} ] \\ \wedge \mathbb {I} [ \tau_ {\text {s m a l l}} <   \operatorname {I R M} (d; \pi_ {\theta}) <   \tau_ {\text {l a r g e}} ]. \end{array} \tag {9} \\ \end{array}
$$

where $\mathrm{LossDiff - IRM}(d;\pi_{\theta};\mathcal{D}_{\mathrm{val}})\in \{0,1\}$ , $(\xi_{\mathrm{small}},\xi_{\mathrm{large}})$ and $(\tau_{\mathrm{small}},\tau_{\mathrm{large}})$ are percentile thresholds that define the medium ranges for LossDiff and IRM, respectively. The procedure is as follows: we first warm up $\pi_{\theta}$ by training for a short stage (e.g., one epoch) on the training set, then obtain $\pi_{\theta_{\mathrm{val}}}$ by training for one stage on the validation set. We then compute LossDiff using both $\pi_{\theta}$ and $\pi_{\theta_{\mathrm{val}}}$ , and IRM using $\pi_{\theta}$ . Based on the combined rule in Eq. (9), we select preference data and retrain $\pi_{\theta}$ for a longer stage (e.g., two epochs in our experiments).

Table 3: Performance of LossDiff-IRM and baselines using DPO and SLiC. Cell background colors indicate relative performance: darker colors denote better results within each model group.   
Figure 3: Ablation study on WinRate. Comparison of LossDiff-IRM vs. its ablations that select data using only LossDiff ("w/ LossDiff") or only IRM ("w/ IRM"). Top: DPO training. Bottom: SLiC training. Single-Score results are provided in Appendix E.1 and Figure 12.   

<table><tr><td rowspan="2">Methods</td><td rowspan="2">Dataset Ratio</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td><td colspan="2">Arena-Hard</td><td rowspan="2">Methods</td><td rowspan="2">Dataset Ratio</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td><td colspan="2">Arena-Hard</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td colspan="10">Llama-3.1-B (DPO)</td><td colspan="10">Qwen3-8B-Base (DPO)</td></tr><tr><td colspan="2">SFT</td><td>3.60</td><td>-</td><td>3.53</td><td>-</td><td>3.98</td><td>-</td><td>2.63</td><td>-</td><td colspan="2">SFT</td><td>6.97</td><td>-</td><td>6.88</td><td>-</td><td>7.94</td><td>-</td><td>6.64</td><td>-</td></tr><tr><td>Full Data</td><td>100%</td><td>5.77</td><td>77.61</td><td>5.87</td><td>78.41</td><td>6.04</td><td>73.75</td><td>4.68</td><td>81.39</td><td>Full Data</td><td>100%</td><td>7.64</td><td>61.41</td><td>7.92</td><td>63.85</td><td>8.21</td><td>62.14</td><td>7.58</td><td>59.61</td></tr><tr><td>Random</td><td>64%</td><td>5.52</td><td>74.83</td><td>5.59</td><td>75.93</td><td>5.46</td><td>68.13</td><td>4.64</td><td>81.27</td><td>Random</td><td>64%</td><td>7.71</td><td>61.47</td><td>7.94</td><td>64.12</td><td>8.26</td><td>58.93</td><td>7.57</td><td>62.07</td></tr><tr><td>GPT4</td><td>64%</td><td>6.04</td><td>80.57</td><td>6.21</td><td>81.09</td><td>6.86</td><td>80.31</td><td>4.96</td><td>84.30</td><td>GPT4</td><td>64%</td><td>7.69</td><td>62.19</td><td>8.01</td><td>63.81</td><td>8.28</td><td>52.19</td><td>7.62</td><td>61.53</td></tr><tr><td>Reward Model</td><td>64%</td><td>6.24</td><td>82.68</td><td>6.38</td><td>83.76</td><td>6.45</td><td>76.88</td><td>5.13</td><td>86.19</td><td>Reward Model</td><td>64%</td><td>7.81</td><td>64.19</td><td>8.24</td><td>69.35</td><td>8.56</td><td>66.25</td><td>7.61</td><td>64.78</td></tr><tr><td>LossDiff-IRM</td><td>64%</td><td>6.54</td><td>83.97</td><td>6.84</td><td>87.08</td><td>7.06</td><td>86.88</td><td>5.59</td><td>88.40</td><td>LossDiff-IRM</td><td>64%</td><td>8.05</td><td>67.32</td><td>8.36</td><td>71.52</td><td>8.72</td><td>67.19</td><td>7.83</td><td>68.63</td></tr><tr><td colspan="10">Pythia-2.8B (DPO)</td><td colspan="10">Pythia-1.4B (DPO)</td></tr><tr><td colspan="2">SFT</td><td>3.94</td><td>-</td><td>4.35</td><td>-</td><td>4.66</td><td>-</td><td>2.74</td><td>-</td><td colspan="2">SFT</td><td>3.50</td><td>-</td><td>3.65</td><td>-</td><td>4.20</td><td>-</td><td>2.37</td><td>-</td></tr><tr><td>Full Data</td><td>100%</td><td>4.60</td><td>70.53</td><td>4.95</td><td>67.05</td><td>5.35</td><td>67.50</td><td>2.97</td><td>60.71</td><td>Full Data</td><td>100%</td><td>3.70</td><td>65.88</td><td>3.99</td><td>66.17</td><td>4.71</td><td>64.38</td><td>2.65</td><td>60.24</td></tr><tr><td>Random</td><td>64%</td><td>4.54</td><td>68.27</td><td>4.79</td><td>64.03</td><td>5.15</td><td>68.13</td><td>3.00</td><td>63.25</td><td>Random</td><td>52%</td><td>3.78</td><td>67.43</td><td>4.05</td><td>68.16</td><td>4.56</td><td>61.25</td><td>2.60</td><td>61.64</td></tr><tr><td>GPT4</td><td>64%</td><td>4.71</td><td>72.02</td><td>4.96</td><td>67.10</td><td>5.39</td><td>73.75</td><td>3.08</td><td>64.15</td><td>GPT4</td><td>52%</td><td>3.96</td><td>70.75</td><td>4.28</td><td>70.96</td><td>4.89</td><td>68.75</td><td>2.83</td><td>64.20</td></tr><tr><td>Reward Model</td><td>64%</td><td>4.68</td><td>75.73</td><td>5.09</td><td>70.91</td><td>5.60</td><td>75.95</td><td>3.03</td><td>63.03</td><td>Reward Model</td><td>52%</td><td>3.83</td><td>70.80</td><td>4.18</td><td>70.83</td><td>4.84</td><td>68.75</td><td>2.71</td><td>64.76</td></tr><tr><td>LossDiff-IRM</td><td>64%</td><td>4.90</td><td>79.62</td><td>5.30</td><td>76.03</td><td>5.74</td><td>82.50</td><td>3.26</td><td>71.64</td><td>LossDiff-IRM</td><td>52%</td><td>4.23</td><td>78.49</td><td>4.49</td><td>76.43</td><td>5.28</td><td>76.88</td><td>2.96</td><td>71.72</td></tr><tr><td colspan="10">Pythia-410M (DPO)</td><td colspan="10">Llama-3.1-B (SLIC)</td></tr><tr><td colspan="2">SFT</td><td>2.56</td><td>-</td><td>2.47</td><td>-</td><td>3.15</td><td>-</td><td>1.91</td><td>-</td><td colspan="2">SFT</td><td>3.60</td><td>-</td><td>3.53</td><td>-</td><td>3.98</td><td>-</td><td>2.63</td><td>-</td></tr><tr><td>Full Data</td><td>100%</td><td>2.81</td><td>75.25</td><td>2.77</td><td>73.51</td><td>3.10</td><td>69.37</td><td>2.06</td><td>59.47</td><td>Full Data</td><td>100%</td><td>5.09</td><td>70.72</td><td>5.13</td><td>72.13</td><td>5.40</td><td>71.88</td><td>3.98</td><td>73.75</td></tr><tr><td>Random</td><td>56%</td><td>2.94</td><td>76.03</td><td>2.92</td><td>76.62</td><td>3.58</td><td>70.63</td><td>2.06</td><td>57.08</td><td>Random</td><td>64%</td><td>4.94</td><td>69.52</td><td>4.89</td><td>67.05</td><td>5.26</td><td>67.50</td><td>3.95</td><td>70.35</td></tr><tr><td>GPT4</td><td>56%</td><td>2.95</td><td>76.78</td><td>2.95</td><td>79.81</td><td>3.49</td><td>79.37</td><td>2.15</td><td>61.44</td><td>GPT4</td><td>64%</td><td>5.48</td><td>75.61</td><td>5.40</td><td>72.89</td><td>6.05</td><td>67.81</td><td>4.28</td><td>75.27</td></tr><tr><td>Reward Model</td><td>56%</td><td>2.96</td><td>81.48</td><td>3.02</td><td>80.64</td><td>3.67</td><td>74.38</td><td>2.16</td><td>60.59</td><td>Reward Model</td><td>64%</td><td>5.34</td><td>73.64</td><td>5.54</td><td>75.03</td><td>5.55</td><td>68.75</td><td>4.50</td><td>78.32</td></tr><tr><td>LossDiff-IRM</td><td>56%</td><td>3.30</td><td>86.14</td><td>3.30</td><td>85.16</td><td>3.80</td><td>85.62</td><td>2.38</td><td>69.63</td><td>LossDiff-IRM</td><td>64%</td><td>5.94</td><td>79.51</td><td>5.84</td><td>78.84</td><td>5.85</td><td>76.56</td><td>4.65</td><td>83.12</td></tr><tr><td colspan="10">Qwen3-8B-Base (SLIC)</td><td colspan="10">Pythia-2.8B (SLIC)</td></tr><tr><td colspan="2">SFT</td><td>6.97</td><td>-</td><td>6.88</td><td>-</td><td>7.94</td><td>-</td><td>6.64</td><td>-</td><td colspan="2">SFT</td><td>3.94</td><td>-</td><td>4.35</td><td>-</td><td>4.66</td><td>-</td><td>2.74</td><td>-</td></tr><tr><td>Full Data</td><td>100%</td><td>7.55</td><td>59.54</td><td>7.61</td><td>59.71</td><td>8.05</td><td>54.69</td><td>7.21</td><td>59.61</td><td>Full Data</td><td>100%</td><td>4.36</td><td>67.46</td><td>4.48</td><td>61.66</td><td>4.90</td><td>65.00</td><td>2.93</td><td>59.04</td></tr><tr><td>Random</td><td>64%</td><td>7.57</td><td>57.76</td><td>7.63</td><td>62.05</td><td>7.97</td><td>47.94</td><td>7.25</td><td>59.18</td><td>Random</td><td>64%</td><td>4.31</td><td>63.00</td><td>4.56</td><td>59.73</td><td>5.16</td><td>65.62</td><td>2.98</td><td>57.58</td></tr><tr><td>GPT4</td><td>64%</td><td>7.64</td><td>59.91</td><td>7.89</td><td>63.62</td><td>8.21</td><td>58.37</td><td>7.33</td><td>59.47</td><td>GPT4</td><td>64%</td><td>4.50</td><td>69.09</td><td>4.73</td><td>63.00</td><td>5.12</td><td>65.62</td><td>2.89</td><td>58.38</td></tr><tr><td>Reward Model</td><td>64%</td><td>7.74</td><td>62.47</td><td>8.09</td><td>66.57</td><td>8.50</td><td>63.44</td><td>7.38</td><td>62.27</td><td>Reward Model</td><td>64%</td><td>4.43</td><td>70.03</td><td>4.76</td><td>64.92</td><td>5.50</td><td>71.88</td><td>2.91</td><td>59.18</td></tr><tr><td>LossDiff-IRM</td><td>64%</td><td>7.87</td><td>64.40</td><td>8.11</td><td>67.58</td><td>8.44</td><td>61.12</td><td>7.61</td><td>62.20</td><td>LossDiff-IRM</td><td>64%</td><td>4.82</td><td>76.36</td><td>5.02</td><td>68.85</td><td>5.47</td><td>74.38</td><td>3.19</td><td>64.83</td></tr><tr><td colspan="10">Pythia-1.4B (SLIC)</td><td colspan="10">Pythia-410M (SLIC)</td></tr><tr><td colspan="2">SFT</td><td>3.50</td><td>-</td><td>3.65</td><td>-</td><td>4.20</td><td>-</td><td>2.37</td><td>-</td><td colspan="2">SFT</td><td>2.56</td><td>-</td><td>2.47</td><td>-</td><td>3.15</td><td>-</td><td>1.91</td><td>-</td></tr><tr><td>Full Data</td><td>100%</td><td>3.66</td><td>63.58</td><td>3.98</td><td>63.68</td><td>4.67</td><td>60.00</td><td>2.65</td><td>58.95</td><td>Full Data</td><td>100%</td><td>2.81</td><td>73.80</td><td>2.82</td><td>73.91</td><td>3.31</td><td>71.25</td><td>2.03</td><td>57.49</td></tr><tr><td>Random</td><td>52%</td><td>3.81</td><td>66.18</td><td>3.96</td><td>63.99</td><td>4.34</td><td>56.25</td><td>2.66</td><td>60.26</td><td>Random</td><td>56%</td><td>2.67</td><td>69.23</td><td>2.69</td><td>70.68</td><td>3.09</td><td>63.12</td><td>2.14</td><td>59.77</td></tr><tr><td>GPT4</td><td>52%</td><td>3.84</td><td>69.24</td><td>4.12</td><td>65.55</td><td>4.69</td><td>63.75</td><td>2.68</td><td>59.80</td><td>GPT4</td><td>56%</td><td>2.80</td><td>72.75</td><td>2.85</td><td>74.53</td><td>3.23</td><td>75.62</td><td>2.15</td><td>60.07</td></tr><tr><td>Reward Model</td><td>52%</td><td>3.82</td><td>66.57</td><td>4.04</td><td>69.20</td><td>4.67</td><td>65.62</td><td>2.67</td><td>61.95</td><td>Reward Model</td><td>56%</td><td>2.87</td><td>77.41</td><td>2.94</td><td>78.39</td><td>3.50</td><td>75.00</td><td>2.15</td><td>60.11</td></tr><tr><td>LossDiff-IRM</td><td>52%</td><td>4.14</td><td>74.25</td><td>4.39</td><td>72.69</td><td>4.88</td><td>71.25</td><td>2.85</td><td>67.76</td><td>LossDiff-IRM</td><td>56%</td><td>3.07</td><td>80.08</td><td>3.09</td><td>84.39</td><td>3.83</td><td>79.36</td><td>2.21</td><td>62.40</td></tr><tr><td colspan="10">DPO Ablation on UltraFeedback (Win Rate)</td><td colspan="10">DPO Ablation on AlpacaEval (Win Rate)</td></tr><tr><td colspan="10">Win Rate (%)</td><td colspan="10">Win Rate (%)</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td colspan="2"></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

Empirical evidence. We quantify the overlap of two selected sets using the Overlap Coefficient $\operatorname{Overlap}(A, B) = \frac{A \cap B}{\min\{|A|, |B|\}} \in [0,1]$ . As reported in Table 2, the combined selector LossDiff-IRM achieves a higher Overlap Coefficient with the exact TIF-selected set than using LossDiff or IRM alone across Qwen3-0.6B-Base and Llama-3.2-1B. This indicates that combining the two scoring functions yields a selection that more closely approximates the TIF while while being more computationally efficient at scale. As shown in the bottom of Table 1, LossDiff-IRM requires substantially less time and achieves higher throughput; for example, on Llama-3.2-1B it takes about 5 minutes versus roughly 10 hours for exact IF.

# 5 EXPERIMENTS

# 5.1 EXPERIMENTAL SETUP

Setup. Our experiments are conducted on diverse LLM families, including Llama-3.1-8B (Vavekanand & Sam, 2024), Qwen3-8B-Base (Yang et al., 2025), and the Pythia series (2.8B/1.4B/410M) (Biderman et al., 2023). Following prior work (Ko et al., 2024; Wu et al., 2024a), each pretrained LLM is first initialized with one epoch of supervised fine-tuning (SFT) on UltraChat-200k (Tunstall et al., 2024), which serves as the starting point for subsequent alignment. We adopt UltraFeedback-Binarized (Cui et al., 2023) as the alignment dataset, consistent with previous studies (Pattnaik et al., 2024; Gao et al., 2025; Ko et al., 2024). For validation set, we perform stratified sampling to select $20\%$ of the alignment data according to the GPT-4 score margin between the chosen and rejected responses, and use the remaining $80\%$ as training set. We employ

Table 4: Performance comparisons of LossDiff-IRM with existing methods, including CurriDPO (Pattnaik et al., 2024), $M_{\mathrm{AP}}$ (Huang et al., 2025), and RS-DPO (Khaki et al., 2024).   

<table><tr><td rowspan="2">Training Data</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td><td colspan="2">Arena-Hard</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td colspan="9">Llama-3.1-8B (DPO)</td></tr><tr><td>CurriDPO-GPT4</td><td>5.47</td><td>74.23</td><td>5.53</td><td>75.01</td><td>5.84</td><td>74.06</td><td>4.55</td><td>79.77</td></tr><tr><td>CurriDPO-Reward Model</td><td>5.51</td><td>74.62</td><td>5.54</td><td>74.29</td><td>5.59</td><td>74.06</td><td>4.62</td><td>79.49</td></tr><tr><td>\(M_{\text{AP}}\)</td><td>6.04</td><td>79.99</td><td>6.21</td><td>80.88</td><td>6.34</td><td>74.69</td><td>5.08</td><td>85.30</td></tr><tr><td>RS-DPO</td><td>5.70</td><td>75.98</td><td>6.39</td><td>84.84</td><td>7.04</td><td>82.81</td><td>4.69</td><td>82.05</td></tr><tr><td>LossDiff-IRM</td><td>6.54</td><td>83.97</td><td>6.84</td><td>87.08</td><td>7.06</td><td>86.88</td><td>5.59</td><td>88.40</td></tr><tr><td colspan="9">Qwen3-8B-Base (DPO)</td></tr><tr><td>CurriDPO-GPT4</td><td>7.61</td><td>61.04</td><td>7.74</td><td>62.35</td><td>8.16</td><td>54.69</td><td>7.52</td><td>62.51</td></tr><tr><td>CurriDPO-Reward Model</td><td>7.60</td><td>59.62</td><td>7.84</td><td>61.96</td><td>8.20</td><td>61.58</td><td>7.55</td><td>63.97</td></tr><tr><td>\(M_{\text{AP}}\)</td><td>7.95</td><td>67.84</td><td>8.31</td><td>71.11</td><td>8.62</td><td>66.87</td><td>7.72</td><td>66.55</td></tr><tr><td>RS-DPO</td><td>7.88</td><td>64.87</td><td>8.36</td><td>74.07</td><td>8.93</td><td>71.90</td><td>7.48</td><td>61.32</td></tr><tr><td>LossDiff-IRM</td><td>8.05</td><td>67.32</td><td>8.36</td><td>71.52</td><td>8.72</td><td>67.19</td><td>7.83</td><td>68.63</td></tr></table>

![](images/aedd58594ada0d2ccf60fa264e32ff7a54e3adb1a534cbe83ecbcbe194627c73.jpg)

![](images/6036cb3b1b40640c31381709ac4ae7e98e9d43fc532b8428f71162ab911870bb.jpg)

![](images/0b5eece9d3d5c83982a7089569a75e7a56bbb9869d2a79ab5c04ea96ec05f7c4.jpg)

![](images/c3d5fa608efe8cb00de0468886a07e7b74a90721b70c96271c3ed04602b455f0.jpg)  
Figure 4: Impact of noisy validation set. Performance curves across different noise rates $r = \{0.0, 0.1, 0.2, 0.3, 0.4\}$ ; dashed lines denote performance of Full-Data training.

DPO (Rafailov et al., 2023) and SLiC (Zhao et al., 2023) as core preference optimization algorithms used in our experiments. More details of experimental settings are provided in Appendix D.

Evaluation Setup. We evaluate the aligned LLMs on open-ended generation tasks using both in-distribution (ID) and out-of-distribution (OOD) benchmarks. The ID evaluation is conducted on the UltraFeedback test split, while OOD evaluation includes AlpacaEval (Li et al., 2023), Vicuna-Bench (Chiang et al., 2023), and Arena-Hard (Li et al., 2024). We compare against full-data training (Full Data) and several preference data selection strategies commonly used in prior work (Pattnaik et al., 2024; Deng et al., 2025; Morimura et al., 2024): random sampling (Random), GPT-4 score filtering (GPT4), and external reward-model filtering (Reward Model). We also compare with several existing methods: curriculum learning-based CurriDPO (Pattnaik et al., 2024), margin-based selection $M_{\mathrm{AP}}$ (Huang et al., 2025), and rejection sampling-based preference data generation method RS-DPO (Khaki et al., 2024). All methods are trained under the same setup for a fair comparison. We report two evaluation metrics via LLM-as-Judge (Zheng et al., 2023a): Single Score (Single) and Length-controlled Win Rate vs. SFT (WinRate). Further details are in Appendix D.3.

# 5.2 EXPERIMENTAL RESULTS

# 5.2.1 MAIN PERFORMANCE OF LOSS-IRM FOR PREFERENCE DATA SELECTION

LossDiff-IRM achieves better performance. Table 3 summarizes the performance of Loss-IRM and competitors with DPO and SLiC. Across diverse LLM families, benchmarks and metrics, it can be observed that LossDiff-IRM occupies more darker cells, and surpasses full-data training while using only about $50\% - 65\%$ of the data, indicating stronger performance. Specifically, compared to full-data training, LossDiff-IRM achieves average WinRate improvements of $+11.42\%$ , $+15.14\%$ , $+16.63\%$ , $+18.28\%$ and $+17.71\%$ on Llama-3.1-8B, Qwen3-8B-Base, and Pythia-2.8B/1.4B/410M with DPO, respectively. Furthermore, we compute exact TIF on smaller Pythia-410M. Table 5 shows that training on data selected by exact TIF and by LossDiff-IRM achieves comparable performance. These results demonstrate the effectiveness and superiority of Loss-IRM in selecting real valuable preference pairs that are really beneficial for current model alignment training.

LossDiff-IRM outperforms several data-centric baselines. Table 4 reports the performance comparisons of LossDiff-IRM with several existing data-centric methods. It can be observed that our

Table 5: Exact TIF vs. LossDiff-IRM. Performance comparison of Pythia-410M trained on data selected by Exact TIF or LossDiff-IRM.   

<table><tr><td rowspan="2">Method</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td colspan="7">Pythia-410M (DPO)</td></tr><tr><td>Full Data</td><td>2.81</td><td>75.25</td><td>2.77</td><td>73.51</td><td>3.10</td><td>69.37</td></tr><tr><td>LossDiff-IRM</td><td>3.30</td><td>86.14</td><td>3.30</td><td>85.16</td><td>3.80</td><td>85.62</td></tr><tr><td>Exact TIF</td><td>3.13</td><td>85.42</td><td>3.21</td><td>86.19</td><td>4.01</td><td>84.38</td></tr></table>

![](images/998be47a802eaa09bd358ef1fc68d008f6ff8ac4404d8ca0c1d0dcf922b5b9fc.jpg)  
Figure 5: Overlap Coefficient of selections across five models.

Table 6: Performance of training DPO and SLiC on Selected vs. Dropped set by LossDiff-IRM. Comparison of training on Full Data, the LossDiff-IRM-selected data, and the dropped data.   

<table><tr><td rowspan="2">Training Data</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td></td><td colspan="6">Llama-3.1-8B (DPO)</td><td colspan="6">Qwen3-8B-Base (DPO)</td></tr><tr><td>- Full Data</td><td>5.77</td><td>77.61</td><td>5.87</td><td>78.41</td><td>6.04</td><td>73.75</td><td>7.64</td><td>61.41</td><td>7.92</td><td>63.85</td><td>8.21</td><td>62.14</td></tr><tr><td>- w/ Selected Data</td><td>6.54</td><td>83.97</td><td>6.84</td><td>87.08</td><td>7.06</td><td>86.88</td><td>8.05</td><td>67.32</td><td>8.36</td><td>71.52</td><td>8.72</td><td>67.19</td></tr><tr><td>- w/ Dropped Data</td><td>4.56</td><td>64.25</td><td>4.48</td><td>61.15</td><td>4.69</td><td>62.81</td><td>7.51</td><td>54.82</td><td>7.58</td><td>58.33</td><td>7.79</td><td>46.88</td></tr><tr><td></td><td colspan="6">Llama-3.1-8B (SLiC)</td><td colspan="6">Qwen3-8B-Base (SLiC)</td></tr><tr><td>- Full Data</td><td>5.09</td><td>70.72</td><td>5.13</td><td>72.13</td><td>5.40</td><td>71.88</td><td>7.55</td><td>59.54</td><td>7.61</td><td>59.71</td><td>8.05</td><td>54.69</td></tr><tr><td>- w/ Selected Data</td><td>5.94</td><td>79.51</td><td>5.84</td><td>78.84</td><td>5.85</td><td>76.56</td><td>7.87</td><td>64.40</td><td>8.11</td><td>67.58</td><td>8.44</td><td>61.12</td></tr><tr><td>- w/ Dropped Data</td><td>4.22</td><td>60.08</td><td>4.33</td><td>59.37</td><td>4.89</td><td>62.81</td><td>7.37</td><td>56.67</td><td>7.33</td><td>55.79</td><td>8.21</td><td>56.72</td></tr></table>

LossDiff-IRM outperforms these competitors on the most cases. Specifically, the average improvement of WinRate achieves $+2.62\%$ over the best baselines across two models, especially achieving improvements of $+6.45\%$ on average on Llama-3.8-8B. These results suggest the effectiveness of our IF-driven analysis and LossDiff-IRM data selection strategy. Additionally, compared to CurriDPO relied on external signals (GPT4 or reward model scores), $M_{\mathrm{AP}}$ and RS-DPO, which adopt implicit reward margins or generate model-specific preference pairs using the SFT model and thus partially incorporate the model's perspective, emerge as strong competitors. This aligns with the underlying philosophy of our idea: valuable preference data are model-dependent, rather than relying on external heuristics. The cost analysis between LossDiff-IRM and RS-DPO is provided in Appendix E.5.

Preference data quality is model-dependent. We observe that LossDiff-IRM outperforms selection based on Random, GPT4 score or external reward model, with only a few single-case exceptions, e.g., Qwen3-8B-Base on Vicuna-Bench under SLiC. Under DPO, relative to the second-best result, LossDiff-IRM delivers average WinRate improvements of $+4.07\%$ , $+3.84\%$ , $+8.28\%$ , $+10.29\%$ and $+8.13\%$ on Llama-3.1-8B, Qwen3-8B-Base, and Pythia-2.8B/1.4B/410M, respectively. Notably, GPT4 score selection can even reduce performance, such as on Qwen3-8B-Base with DPO. Moreover, Figure 5 shows that the Overlap Coefficient between selections varies across models; pairs within the same family (e.g., Pythia) exhibit higher overlap than cross-family pairs. Altogether, these findings indicate that preference data quality is inherently model dependent, and static or model-agnostic selectors may benefit one model yet harm another.

LossDiff-IRM is compatible to different preference optimization methods. For both DPO and SLiC, LossDiff-IRM selection yields consistent and often substantial gains across diverse LLM families and architectures, indicating the generality of the LossDiff-IRM method. This compatibility stems from that the derivation and analysis of LossDiff-IRM criterion do not involve any strong assumption about certain preference optimization algorithm, so that diverse methods can be initiated under our LossDiff-IRM criterion, which serves as a plug-and-play preference data selection step.

# 5.2.2 FURTHER ANALYSIS

Combining LossDiff and IRM outperforms either alone. Figure 3 reports WinRate for LossDiff-IRM and its two ablations: “w/ LossDiff” and “w/ IRM”, which select pairs using only LossDiff or only IRM, respectively. Across both DPO and SLiC, the combined scoring function LossDiff-IRM performs better than either single variant. This matches our intent: combining the two scoring functions to offset specific errors each incurs when used alone to approximate TIF in data selection.

Dropped data is low-value for the current model alignment. We train DPO and SLiC using only the subset that LossDiff-IRM drops and compare against Full Data and the LossDiff-IRM-selected

![](images/6f86bcac00fdd154ee7ff93812abe2ffefb6409b6ac87f522e886051edadae69.jpg)

![](images/be2a37198741ec3f2e62721a2c11740668ec184b3caa0825ec6e4b08e431e3cc.jpg)

![](images/7eed58cee39d8943afcec5a39772925763a3a0991c6600bd7075f33415ea848a.jpg)

![](images/407957bcb06373852c30afa8b05220a84b9289f9d5ea94cbed3f5275be9f46b0.jpg)  
Figure 6: Analysis of percentile thresholds $\xi_{\mathrm{small}}, \xi_{\mathrm{large}}, \tau_{\mathrm{small}}, \tau_{\mathrm{large}}$ of Llama-3.1-8B. We vary $\xi_{\mathrm{small}} = (100 - \xi_{\mathrm{large}})$ and $\tau_{\mathrm{small}} = (100 - \tau_{\mathrm{large}})$ with in $\{0, 10, 20, 30\}$ . Further analysis of Qwen3-8B-Base is illustrated in Figure 14 and Appendix E.6.

![](images/7d93719bb726b3065771b5da1fc946967334f35c6e3d9b38a21d33c970adc05a.jpg)  
Figure 7: Visualization of layer-wise IF value computed on Qwen3-0.6B-Base.

subset. Table 6 shows that training "w/ Dropped Data" yields the worst performance; in particular, it reduces average WinRate by $-12.59\%$ relative to full-data training across two models and both alignment methods, and even drops to $46.88\%$ on Vicuna-Bench with Qwen3-8B-Base (SLiC). By contrast, "w/ Selected Data" consistently improves alignment, indicating that LossDiff-IRM filters out low-value pairs and favors data that really benefits the current model alignment learning.

LossDiff-IRM exhibits a certain robustness under validation-set noise. We corrupt the validation set by flipping the chosen/rejected labels at rates $r \in \{0.1, 0.2, 0.3, 0.4\}$ and then re-run selection. Figure 4 shows the expected downward trend in performance as $r$ increases, since LossDiff-IRM (and TIF) uses the validation set to orient the score. Surprisingly, in many cases the selection upon noisy validation set still exceeds full-data training (dashed lines) under noisy validation set. We attribute this to the fact that LossDiff-IRM tends to medium-value data that are less sensitive to validation noise. These results suggest the robustness of LossDiff-IRM to noisy validation set.

Analysis of percentile thresholds $\xi_{\mathrm{small}}, \xi_{\mathrm{large}}, \tau_{\mathrm{small}}, \tau_{\mathrm{large}}$ . The percentile thresholds of LossDiff-IRM are tuned as hyperparameters. We vary $\xi_{\mathrm{small}} = (100 - \xi_{\mathrm{large}})$ and $\tau_{\mathrm{small}} = (100 - \tau_{\mathrm{large}})$ with in $\{0, 10, 20, 30\}$ . Figure 6 illustrates the performance curves varying with different thresholds for Llama-3.1-8B (DPO) across four benchmarks. It can be observed a rough trend: performance first improves and then degrades as the thresholds become stricter, that is, as more data are filtered out. This observation is expected, because initially, the threshold helps remove low-quality data; however, beyond a certain point, the filtering starts to exclude informative and high-quality data, leading to performance degradation. More analysis on Qwen3-8B-Base is provided in Appendix E.6.

IF values are not confined to specific layers. Figure 7 shows that IF may concentrate in certain layers or spread across all layers, implying that layer-wise computation alone cannot reliably approximate the exact IF and motivating the need for proxies such as our LossDiff-IRM. More visualization of IF computed on other LLMs are provided in Appendix E.2.

# 6 CONCLUSION

In this work, we propose the Truncated Influence Function (TIF) as a principled lens to analyze preference data quality in LLM alignment. Unlike prior approaches that treat data quality as an inherent property of the data, our analysis adopts a model-side perspective and reveals that medium-IF pairs, rather than small- or large-IF ones, provide the most effective training signal. To make TIF practical at scale, we further introduce the LossDiff-IRM approximation, which closely matches TIF while being far more efficient. Experiments demonstrate that LossDiff-IRM enables a "less is more" effect, where using fewer but higher-quality preference pairs yields better alignment performance.

# ACKNOWLEDGMENTS

ZZZ, QZW, JNZ and BH were supported by RGC General Research Fund No. 12200725, RIKEN Collaborative Research Fund, and HKBU CSD Departmental Incentive Scheme. MS was supported by JST ASPIRE Grant Number JPMJAP25B1. JCY is supported by National Natural Science Foundation of China (No. 62306178) and STCSM (No. 22DZ2229005).

# ETHICS STATEMENT

This study adheres to the Code of Ethics. It relies only on publicly available models and datasets, without the use of sensitive or privacy data, and poses no identifiable risks concerning privacy, security, or fairness. The work is conducted purely for scientific purposes, and no conflicts of interest are involved.

# REPRODUCIBILITY STATEMENT

We are committed to ensure the reproducibility of our proposed method. The detailed descriptions of our approach and experimental settings are all provided in this paper. The corresponding source code is released at https://github.com/tmlr-group/TIF_LossDiff-IRM. Both backbone models and datasets used in our work are publicly available. Furthermore, all parameters, hyperparameters, and procedural steps required to reproduce our results are thoroughly recorded in the Experimental Details section and corresponding Appendix. We believe that these components provide the community with details necessary to verify and reproduce our work.

# REFERENCES

Alon Albalak, Yanai Elazar, Sang Michael Xie, Shayne Longpre, Nathan Lambert, Xinyi Wang, Niklas Muennighoff, Bairu Hou, Liangming Pan, Haewon Jeong, et al. A survey on data selection for language models. arXiv preprint arXiv:2402.16827, 2024.   
Mohammad Gheshlaghi Azar, Zhaohan Daniel Guo, Bilal Piot, Remi Munos, Mark Rowland, Michal Valko, and Daniele Calandriello. A general theoretical paradigm to understand learning from human preferences. In International Conference on Artificial Intelligence and Statistics, pp. 4447-4455. PMLR, 2024.   
Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. arXiv preprint arXiv:2204.05862, 2022a.   
Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. arXiv preprint arXiv:2204.05862, 2022b.   
Stella Biderman, Hailey Schoelkopf, Quentin Gregory Anthony, Herbie Bradley, Kyle O'Brien, Eric Hallahan, Mohammad Aflah Khan, Shivanshu Purohit, USVSN Sai Prashanth, Edward Raff, et al. Pythia: A suite for analyzing large language models across training and scaling. In International Conference on Machine Learning, pp. 2397-2430. PMLR, 2023.   
Ralph Allan Bradley and Milton E Terry. Rank analysis of incomplete block designs: I. the method of paired comparisons. Biometrika, 39(3/4):324-345, 1952.   
Tianchi Cai, Xierui Song, Jiyan Jiang, Fei Teng, Jinjie Gu, and Guannan Zhang. Ulma: Unified language model alignment with human demonstration and point-wise preference. arXiv preprint arXiv:2312.02554, 2023.   
Liang Chen, Xueting Han, Qizhou Wang, Bo Han, Jing Bai, Hinrich Schutze, and Kam-Fai Wong. Eepo: Exploration-enhanced policy optimization via sample-then-forget. In The Fourteenth International Conference on Learning Representations, 2026.

Lichang Chen, Shiyang Li, Jun Yan, Hai Wang, Kalpa Gunaratna, Vikas Yadav, Zheng Tang, Vijay Srinivasan, Tianyi Zhou, Heng Huang, et al. Alpagasus: Training a better alpaca with fewer data. In The Twelfth International Conference on Learning Representations, 2024.   
Wei-Lin Chiang, Zhuohan Li, Ziqing Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E Gonzalez, et al. Vicuna: An open-source chatbot impressing gpt-4 with $90\%$ * chatgpt quality. See https://vicuna.lmsys.org (accessed 14 April 2023), 2(3):6, 2023.   
Israel Cohen, Yiteng Huang, Jingdong Chen, Jacob Benesty, Jacob Benesty, Jingdong Chen, Yiteng Huang, and Israel Cohen. Pearson correlation coefficient. Noise reduction in speech processing, pp. 1-4, 2009.   
Ganqu Cui, Lifan Yuan, Ning Ding, Guanming Yao, Bingxiang He, Wei Zhu, Yuan Ni, Guotong Xie, Ruobing Xie, Yankai Lin, et al. Ultrafeedback: Boosting language models with scaled ai feedback. arXiv preprint arXiv:2310.01377, 2023.   
Xun Deng, Han Zhong, Rui Ai, Fuli Feng, Zheng Wang, and Xiangnan He. Less is more: Improving llm alignment via preference data selection. arXiv preprint arXiv:2502.14560, 2025.   
Ning Ding, Yulin Chen, Bokai Xu, Yujia Qin, Shengding Hu, Zhiyuan Liu, Maosong Sun, and Bowen Zhou. Enhancing chat language models by scaling high-quality instructional conversations. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 3029-3051, 2023.   
Yann Dubois, Chen Xuechen Li, Rohan Taori, Tianyi Zhang, Ishaan Gulrajani, Jimmy Ba, Carlos Guestrin, Percy S Liang, and Tatsunori B Hashimoto. Alpacafarm: A simulation framework for methods that learn from human feedback. Advances in Neural Information Processing Systems, 36:30039-30069, 2023.   
André Elisseeff, Massimiliano Pontil, et al. Leave-one-out error and stability of learning algorithms with applications. NATO science series sub series iii computer and systems sciences, 190:111-130, 2003.   
Kawin Ethayarajh, Winnie Xu, Niklas Muennighoff, Dan Jurafsky, and Douwe Kiela. Kto: Model alignment as prospect theoretic optimization. arXiv preprint arXiv:2402.01306, 2024.   
Theodoros Evgeniou, Massimiliano Pontil, and André Elisseeff. Leave one out error, stability, and generalization of voting combinations of classifiers. Machine learning, 55:71-97, 2004.   
Chengqian Gao, Haonan Li, Liu Liu, Zeke Xie, Peilin Zhao, and Zhiqiang Xu. Principled data selection for alignment: The hidden risks of difficult examples. arXiv preprint arXiv:2502.09650, 2025.   
Roger Grosse, Juhan Bae, Cem Anil, Nelson Elhage, Alex Tamkin, Amirhossein Tajdini, Benoit Steiner, Dustin Li, Esin Durmus, Ethan Perez, et al. Studying large language model generalization with influence functions. arXiv preprint arXiv:2308.03296, 2023.   
Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.   
Frank R Hampel. The influence curve and its role in robust estimation. Journal of the american statistical association, 69(346):383-393, 1974.   
Jan Hauke and Tomasz Kossowski. Comparison of values of pearson's and spearman's correlation coefficients on the same sets of data. *Quaestiones geographicae*, 30(2):87-93, 2011.   
Kexin Huang, Junkang Wu, Ziqian Chen, Xue Wang, Jinyang Gao, Bolin Ding, Jiancan Wu, Xiangnan He, and Xiang Wang. Larger or smaller reward margins to select preferences for llm alignment? In Forty-second International Conference on Machine Learning, 2025.

Saeed Khaki, JinJin Li, Lan Ma, Liu Yang, and Prathap Ramachandra. Rs-dpo: A hybrid rejection sampling and direct preference optimization method for alignment of large language models. In Findings of the Association for Computational Linguistics: NAACL 2024, pp. 1665-1680, 2024.   
Jongwoo Ko, Saket Dingliwal, Bhavana Ganesh, Sailik Sengupta, Sravan Babu Bodapati, and Aram Galstyan. Sera: Self-reviewing and alignment of llms using implicit reward margins. In *The Thirteenth International Conference on Learning Representations*, 2024.   
Pang Wei Koh and Percy Liang. Understanding black-box predictions via influence functions. In International conference on machine learning, pp. 1885-1894. PMLR, 2017.   
Keyi Kong, Xilie Xu, Di Wang, Jingfeng Zhang, and Mohan S Kankanhalli. Perplexity-aware correction for robust alignment with noisy preferences. Advances in Neural Information Processing Systems, 37:28296-28321, 2024.   
Andreas Köpf, Yannic Kilcher, Dimitri Von Rütte, Sotiris Anagnostidis, Zhi Rui Tam, Keith Stevens, Abdullah Barhoum, Duc Nguyen, Oliver Stanley, Richard Nagyfi, et al. Openassistant conversations-democratizing large language model alignment. Advances in Neural Information Processing Systems, 36:47669-47681, 2023.   
Yongchan Kwon, Eric Wu, Kevin Wu, and James Zou. Datainf: Efficiently estimating data influence in lora-tuned llms and diffusion models. In The Twelfth International Conference on Learning Representations, 2024.   
Nathan Lambert, Valentina Pyatkin, Jacob Morrison, LJ Miranda, Bill Yuchen Lin, Khyathi Chandu, Nouha Dziri, Sachin Kumar, Tom Zick, Yejin Choi, et al. Rewardbench: Evaluating reward models for language modeling. arXiv preprint arXiv:2403.13787, 2024.   
Kemou Li, Qizhou Wang, Yue Wang, Fengpeng Li, Jun Liu, Bo Han, and Jiantao Zhou. Llm unlearning with llm beliefs. In The Fourteenth International Conference on Learning Representations, 2026.   
Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. arXiv preprint arXiv:2406.11939, 2024.   
Xuechen Li, Tianyi Zhang, Yann Dubois, Rohan Taori, Ishaan Gulrajani, Carlos Guestrin, Percy Liang, and Tatsunori B Hashimoto. Alpacaeval: An automatic evaluator of instruction-following models, 2023.   
Tianqi Liu, Yao Zhao, Rishabh Joshi, Misha Khalman, Mohammad Saleh, Peter J Liu, and Jialu Liu. Statistical rejection sampling improves preference optimization. In The Twelfth International Conference on Learning Representations, 2024.   
Yu Meng, Mengzhou Xia, and Danqi Chen. Simpo: Simple preference optimization with a reference-free reward. Advances in Neural Information Processing Systems, 37:124198-124235, 2024.   
Yuchun Miao, Sen Zhang, Liang Ding, Rong Bao, Lefei Zhang, and Dacheng Tao. Inform: Mitigating reward hacking in rlhf via information-theoretic reward modeling. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024.   
Tetsuro Morimura, Mitsuki Sakamoto, Yuu Jinnai, Kenshi Abe, and Kaito Ariu. Filtered direct preference optimization. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pp. 22729-22770, 2024.   
William Muldrew, Peter Hayes, Mingtian Zhang, and David Barber. Active preference learning for large language models. In International Conference on Machine Learning, pp. 36577-36590. PMLR, 2024.   
Koichi Nagatsuka, Clifford Broni-Bediako, and Masayasu Atsumi. Length-based curriculum learning for efficient pre-training of language models. New Generation Computing, 41(1):109-134, 2023.

Jinlong Pang, Na Di, Zhaowei Zhu, Jiaheng Wei, Hao Cheng, Chen Qian, and Yang Liu. Token cleaning: Fine-grained data selection for llm supervised fine-tuning. arXiv preprint arXiv:2502.01968, 2025.   
Pulkit Pattnaik, Rishabh Maheshwary, Kelechi Ogueji, Vikas Yadav, and Sathwik Tejaswi Madhusudhan. Enhancing alignment using curriculum learning & ranked preferences. In *Findings of the Association for Computational Linguistics: EMNLP* 2024, pp. 12891-12907, 2024.   
Guilherme Penedo, Quentin Malartic, Daniel Hesslow, Ruxandra Cojocaru, Alessandro Cappelli, Hamza Alobeidli, Baptiste Pannier, Ebtesam Almazrouei, and Julien Launay. The refined web dataset for falcon llm: outperforming curated corpora with web data, and web data only. arXiv preprint arXiv:2306.01116, 2023.   
Yulei Qin, Yuncheng Yang, Pengcheng Guo, Gang Li, Hang Shao, Yuchen Shi, Zihan Xu, Yun Gu, Ke Li, and Xing Sun. Unleashing the power of data tsunami: A comprehensive survey on data assessment and selection for instruction tuning of language models. Transactions on Machine Learning Research, 2024.   
Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. Advances in Neural Information Processing Systems, 36:53728-53741, 2023.   
Gayathri Saranathan, Mahammad Parwez Alam, James Lim, Suparna Bhattacharya, Soon Yee Wong, Martin Foltin, and Cong Xu. Dele: Data efficient llm evaluation. In ICLR 2024 Workshop on Navigating and Addressing Data Problems for Foundation Models, 2024.   
John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.   
Judy Hanwen Shen, Archit Sharma, and Jun Qin. Towards data-centric rlhf: Simple metrics for preference dataset comparison. arXiv preprint arXiv:2409.09603, 2024.   
Yunyi Shen, Hao Sun, and Jean-Francois Ton. Active reward modeling: Adaptive preference labeling for large language model alignment. In *Forty-second International Conference on Machine Learning*, 2025.   
Liping Tang, Nikhil Ranjan, Omkar Pangarkar, Xuezhi Liang, Zhen Wang, Li An, Bhaskar Rao, Linghao Jin, Huijuan Wang, Zhoujun Cheng, et al. TXT360: A top-quality llm pre-training dataset requires the perfect blend, 2024.   
Lewis Tunstall, Edward Emanuel Beeching, Nathan Lambert, Nazneen Rajani, Kashif Rasul, Younes Belkada, Shengyi Huang, Leandro Von Werra, Clémentine Fourrier, Nathan Habib, et al. Zephyr: Direct distillation of lm alignment. In First Conference on Language Modeling, 2024.   
Raja Vavekanand and Kira Sam. Llama 3.1: An in-depth analysis of the next-generation large language model. Preprint, July, 2024.   
Qizhou Wang, Jin Peng Zhou, Zhanke Zhou, Saebyeol Shin, Bo Han, and Kilian Q Weinberger. Rethinking llm unlearning objectives: A gradient perspective and go beyond. In *The Thirteenth International Conference on Learning Representations*, 2025a.   
Yue Wang, Qizhou Wang, Zizhuo Zhang, Ang Li, Gang Niu, Bo Han, and Masashi Sugiyama. What is preference optimization doing, how and why? Arxiv Preprint, 2025b.   
Zhichao Wang, Bin Bi, Shiva Kumar Pentyala, Kiran Ramnath, Sougata Chaudhuri, Shubham Mehrotra, Xiang-Bo Mao, Sitaram Asur, et al. A comprehensive survey of llm alignment techniques: Rlhf, rlaif, ppo, dpo and more. arXiv preprint arXiv:2407.16216, 2024.   
Junkang Wu, Yuexiang Xie, Zhengyi Yang, Jiancan Wu, Jiawei Chen, Jinyang Gao, Bolin Ding, Xiang Wang, and Xiangnan He. Towards robust alignment of language models: Distributionally robustifying direct preference optimization. arXiv preprint arXiv:2407.07880, 2024a.

Junkang Wu, Yuexiang Xie, Zhengyi Yang, Jiancan Wu, Jinyang Gao, Bolin Ding, Xiang Wang, and Xiangnan He. beta-dpo: Direct preference optimization with dynamic beta. Advances in Neural Information Processing Systems, 37:129944-129966, 2024b.   
Shengguang Wu, Keming Lu, Benfeng Xu, Junyang Lin, Qi Su, and Chang Zhou. Self-evolved diverse data sampling for efficient instruction tuning. arXiv preprint arXiv:2311.08182, 2023.   
Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, and Danqi Chen. Less: Selecting influential data for targeted instruction tuning. In International Conference on Machine Learning, pp. 54104-54132. PMLR, 2024.   
Sang Michael Xie, Shibani Santurkar, Tengyu Ma, and Percy S Liang. Data selection for language models via importance resampling. Advances in Neural Information Processing Systems, 36: 34201-34227, 2023.   
Haoran Xu, Amr Sharaf, Yunmo Chen, Weiting Tan, Lingfeng Shen, Benjamin Van Durme, Kenton Murray, and Young Jin Kim. Contrastive preference optimization: pushing the boundaries of llm performance in machine translation. In Proceedings of the 41st International Conference on Machine Learning, pp. 55204-55224, 2024.   
An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.   
Chi Zhang, Huaping Zhong, Kuan Zhang, Chengliang Chai, Rui Wang, Xinlin Zhuang, Tianyi Bai, Jiantao Qiu, Lei Cao, Ju Fan, et al. Harnessing diversity for important data selection in pretraining large language models. arXiv preprint arXiv:2409.16986, 2024a.   
Jiazheng Zhang, Wenqing Jing, Zizhuo Zhang, Zhiheng Xi, Shihan Dou, Rongxiang Weng, Jiahuan Li, Jingang Wang, Mingxu Chai, Shibo Hong, Tao Gui, and Qi Zhang. Two minds better than one: Collaborative reward modeling for llm alignment. arXiv preprint arXiv:2505.10597, 2025.   
Peiyuan Zhang, Guangtao Zeng, Tianduo Wang, and Wei Lu. Tinyllama: An open-source small language model. arXiv preprint arXiv:2401.02385, 2024b.   
Shengyu Zhang, Linfeng Dong, Xiaoya Li, Sen Zhang, Xiaofei Sun, Shuhe Wang, Jiwei Li, Runyi Hu, Tianwei Zhang, Fei Wu, et al. Instruction tuning for large language models: A survey. arXiv preprint arXiv:2308.10792, 2023.   
Zizhuo Zhang, Jianing Zhu, Xinmu Ge, Zihua Zhao, Zhanke Zhou, Xuan Li, Xiao Feng, Jiangchao Yao, and Bo Han. Co-rewarding: Stable self-supervised rl for eliciting reasoning in large language models. In The Fourteenth International Conference on Learning Representations, 2026.   
Yao Zhao, Rishabh Joshi, Tianqi Liu, Misha Khalman, Mohammad Saleh, and Peter J Liu. Slic-hf: Sequence likelihood calibration with human feedback. arXiv preprint arXiv:2305.10425, 2023.   
Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, et al. Judging llm-as-a-judge with mt-bench and chatbot arena. Advances in Neural Information Processing Systems, 36:46595-46623, 2023a.   
Rui Zheng, Shihan Dou, Songyang Gao, Yuan Hua, Wei Shen, Binghai Wang, Yan Liu, Senjie Jin, Yuhao Zhou, Limao Xiong, et al. Delve into ppo: Implementation matters for stable rlhf. In NeurIPS 2023 Workshop on Instruction Tuning and Instruction Following, 2023b.   
Zhanke Zhou, Rong Tao, Jianing Zhu, Yiwen Luo, Zengmao Wang, and Bo Han. Can language models perform robust reasoning in chain-of-thought prompting with noisy rationales? In NeurIPS, 2024.   
Zhanke Zhou, Xiao Feng, Zhaocheng Zhu, Jiangchao Yao, Sanmi Koyejo, and Bo Han. From passive to active reasoning: Can large language models ask the right questions under incomplete information? In ICML, 2025a.   
Zhanke Zhou, Zhaocheng Zhu, Xuan Li, Mikhail Galkin, Xiao Feng, Sanmi Koyejo, Jian Tang, and Bo Han. Landscape of thoughts: Visualizing the reasoning process of large language models. arXiv preprint arXiv:2503.22165, 2025b.

# LLM USAGE STATEMENT

Here we clarify how Large Language Models (LLMs) are used in this work. In preparing the manuscript, LLMs served only as a writing assistants for writing improvements and were not involved in research ideation or the generation of core content. For research methodology, LLM is a core component of our proposed method. Specifically, we utilize the Llama-3.1-8B, Qwen3-8B-Base and Pythia series as our backbone models to validate our proposed method.

# A BACKGROUND AND RELATED WORK

# A.1 SUPPLEMENT TO PRELIMINARY

Reinforcement Learning with Human Feedback (RLHF). RLHF aims to align the given policy model $\pi_{\theta}$ with human preference by optimizing the model to maximize the expected reward value obtained from the reward model (Zhang et al., 2025). The reward model is trained on a preference dataset, quantifying the human preference into scalar values. Typically, the Bradley-Terry (BT) model (Bradley & Terry, 1952) is used to estimate the probability distribution that a chosen response $y_{w}$ is preferred over a rejected one $y_{l}$ as follows:

$$
p \left(y _ {w} \succ y _ {l} \mid x\right) = \frac {\exp \left(r \left(x , y _ {w}\right)\right)}{\exp \left(r \left(x , y _ {w}\right)\right) + \exp \left(r \left(x , y _ {l}\right)\right)} = \sigma \left(r \left(x, y _ {w}\right) - r \left(x, y _ {l}\right)\right), \tag {10}
$$

where $r(x,y)$ denotes the latent reward function, and $\sigma (\cdot)$ is the Sigmoid function. Due to unobservability of the reward function, the traditional RLHF typically follows a two-stage pipeline: a reward model $r_{\phi}(x,y)$ is pretrained on preference data; then, the policy model $\pi_{\theta}$ is updated based on the pretrained reward model using reinforcement learning (RL) algorithm like PPO (Schulman et al., 2017). The overall objective of RLHF can be formulated as follows:

$$
\mathcal {L} _ {\mathrm {R L H F}} (\theta ; \mathcal {D}) = - \mathbb {E} _ {x \sim \mathcal {D}, y \sim \pi_ {\theta} (| x)} \left[ r _ {\phi} (x, y) \right] + \beta \mathbb {D} _ {\mathrm {K L}} \left[ \pi_ {\theta} (y | x) \right\rvert   \left| \pi_ {\text {r e f}} (y | x) \right], \tag {11}
$$

where $\mathbb{D}_{\mathrm{KL}}[\cdot ||\cdot ]$ is the KL-divergence regulation term that constrains the policy model $\pi_{\theta}$ to optimize within the surrounding landscape of the reference model $\pi_{\mathrm{ref}}$ , avoiding policy collapse or training instability during alignment, and $\beta$ is a hyperparameter to control trade-off between reward maximization and KL penalty. The reference model is often the supervised fine-tuned (SFT) model (Zhang et al., 2023) used to initialize the policy LLM.

# A.2 RELATED WORK

LLM Preference Alignment. LLM has achieved remarkable success across a wide range of tasks (Li et al., 2026; Chen et al., 2026). LLM preference alignment aims to steer LLM behaviors toward responses that better reflect human preferences and values (Wang et al., 2024). A common approach is RLHF that trains a reward model to provide reward signals for RL training (Bai et al., 2022b; Zhou et al., 2025a;b). Though effective, the two-stage RLHF pipeline is complex and resource-intensive, suffering from issues like reward hacking (Miao et al., 2024) and unstable optimization (Zheng et al., 2023b; Zhang et al., 2026). To address these limitations, recent studies (Rafailov et al., 2023; Azar et al., 2024; Zhao et al., 2023; Meng et al., 2024; Ethayarajh et al., 2024) have proposed multiple alignment learning objectives that bypass explicit reward modeling, offering a simpler formulation for direct LLM preference alignment, such as DPO (Rafailov et al., 2023), IPO (Azar et al., 2024), SLiC (Zhao et al., 2023; Liu et al., 2024), SimPO (Meng et al., 2024), KTO (Ethayarajh et al., 2024), CPO (Xu et al., 2024) and more (Wu et al., 2024b;a; Liu et al., 2024). Among them, DPO serves as a milestone work that derives the close-form expression of the optimal policy and substitutes it into the Bradley-Terry (BT) model, effectively hiding reward learning within the policy optimization process. SLiC adopts a hinge loss to enlarge the margin between the chosen and rejected responses. SimPO simplifies the DPO formulation and achieves reference model-free optimization. KTO employ prospect theory to directly maximizes the utility of generations rather than log-likelihood of preferences. Overall, while many efforts have been devoted to improving alignment algorithms, relatively little attention (Deng et al., 2025; Gao et al., 2025) has been given to understanding the preference data quality, especially from model perspective.

Data Selection for LLMs. Data selection (Albalak et al., 2024) aims to filter out low-quality or noisy data (Zhou et al., 2024) and retain high-quality data for better training and generalization,

which plays a pivotal role in enhancing the performance and efficiency of LLMs across difference training stages, including pretraining (Penedo et al., 2023; Tang et al., 2024), supervised fine-tuning (SFT) (Pang et al., 2025; Qin et al., 2024), and preference alignment (Shen et al., 2024; Gao et al., 2025). Most existing approaches assess data from multiple considerations, such as importance (Xie et al., 2023) and diversity (Zhang et al., 2024a), using a variety of metrics such as text length (Nagatsuka et al., 2023), perplexity (Kong et al., 2024), text embeddings (Saranathan et al., 2024), or external signals from humans (Wu et al., 2023) or ChatGPT (Chen et al., 2024). We notice that most studies for LLM data selection primarily focus on the first two stages, i.e., pretraining and SFT, whereas the selection of preference data for alignment has received comparatively limited exploration. Existing studies (Pattnaik et al., 2024; Morimura et al., 2024; Deng et al., 2025) often employ off-the-shelf LLMs or pretrained reward models to pre-process preference data. For example, CurriDPO (Pattnaik et al., 2024) leverages the GPT-4 or reward model scores to organize curriculum learning. fDPO (Morimura et al., 2024) integrates a reward model into the DPO training process, filtering preference data based on reward scores. Muldrew et al. (2024) and Shen et al. (2025) incorporate active learning into alignment to improve data quality and annotation efficiency. Overall, these methods share a common trait: they rely on external signals—whether from powerful GPT models, pretrained reward models, or active human labeling—and thereby treat data quality as an inherent property of the data itself, while overlooking the role of the model and training objectives. Motivated by this limitation, we examine preference data quality from the model's perspective to better understand which data are truly valuable for alignment.

# B FORMAL DERIVATION

# B.1 FORMULATIONS OF SLIC LOSS

Definition of SLiC Loss. Unlike DPO loss in Eq. (1), which optimizes a log-ratio difference between chosen and rejected responses, SLiC (Zhao et al., 2023; Liu et al., 2024) minimizes a hinge loss on normalized log-likelihood, formulated as follows:

$$
\mathcal {L} _ {\mathrm {S L i C}} = \mathbb {E} _ {(x, y _ {w}, y _ {l}) \sim \mathcal {D}} \left[ \max  \left(0, 1 - \left(\beta \log \frac {\pi_ {\theta} (y _ {w} | x)}{\pi_ {\mathrm {r e f}} (y _ {w} | x)} - \beta \log \frac {\pi_ {\theta} (y _ {l} | x)}{\pi_ {\mathrm {r e f}} (y _ {l} | x)}\right)\right) \right]. \tag {12}
$$

Intuitively, SLiC loss enforces at least a fixed margin between the chosen and rejected responses. When the margin is satisfied, the loss becomes zero, making the optimization focus on those pairs that violate the margin constraint.

Instantiation of SLiC Loss for Influence Score. By taking SLiC loss into the influence function formulation in Eq. (5), the SLiC-based influence function is derived as follows:

$$
\mathrm {I F} _ {\mathrm {S L i C}} (d; \pi_ {\theta}; \mathcal {D} _ {\text {v a l}}) := \beta^ {2} \mathbb {I} _ {\text {h i n g e}} (d) \left\langle \underbrace {\frac {1}{| \mathcal {D} _ {\text {v a l}} |} \sum_ {i} \mathbb {I} _ {\text {h i n g e}} \left(d _ {\text {v a l}} ^ {(i)}\right) \left(g _ {w} ^ {(i)} - g _ {l} ^ {(i)}\right)} _ {\text {p r e f e r e n c e g e n e r a l i z a t i o n d i r e c t i o n}}, \underbrace {g _ {w} - g _ {l}} _ {\text {c u r r e n t p r e f e r e n c e p a i r d i r e c t i o n}} \right\rangle , \tag {13}
$$

where

$$
\mathbb {I} _ {\text {h i n g e}} (d) = \mathbb {I} [ 1 - \Delta_ {\theta} > 0 ] \quad \text {a n d} \quad \Delta_ {\theta} = \beta \log \left[ \frac {\pi_ {\theta} \left(y _ {w} | x\right)}{\pi_ {\text {r e f}} \left(y _ {w} | x\right)} - \log \frac {\pi_ {\theta} \left(y _ {l} | x\right)}{\pi_ {\text {r e f}} \left(y _ {l} | x\right)} \right]. \tag {14}
$$

Both DPO and SLiC assign higher IF values to preference pairs whose gradient difference direction (i.e., $g_w - g_l$ ) is consistent with that of the validation preferences, and negative influence scores when they oppose. In DPO, the IF is further scaled by $1 - \sigma(\Delta_\theta)$ , assigning near-zero scores to pairs with large $\Delta_\theta$ , i.e., those already well learned by the model. Similarly, SLiC sets the IF to exactly zero for margin-satisfied pairs ( $\Delta_\theta > 1$ ). These well learned pairs naturally fall into the medium-IF region, and are also considered as high-quality data that promote preference generalization.

# B.2 RELATIONSHIP BETWEEN INFLUENCE INFLUNCTION AND LOSSDIFF

To analyze the positive correlation between influence function defined in Eq. (4) and LossDiff defined in Eq. (8), we provide formal justification as follows:

Lemma B.1 (Loss Difference (LossDiff) Correlates with Influence Function (IF)). Assume that the validation-aligned model $\pi_{\theta_{val}}$ is obtained by performing a single gradient descent step from the current model $\pi_{\theta}$ on the loss, i.e., $\theta_{val} = \theta - \eta \nabla_{\theta} \mathcal{L}(\theta; \mathcal{D}_{val})$ , where $\eta$ is the learning rate. For a given training preference pair $d$ , the loss difference and the influence function are positively correlated:

$$
L o s s D i f f (d; \pi_ {\theta}, \pi_ {\theta_ {v a l}}) := \ell (\theta ; d) - \ell (\theta_ {v a l}; d) \propto I (d; \pi_ {\theta}; \mathcal {D} _ {v a l}), \tag {15}
$$

where $I(d;\pi_{\theta};\mathcal{D}_{val})$ is the influence function defined in Eq. (5).

Formal Derivation. By applying a first-order Taylor expansion of the loss $\ell(\theta; d)$ at $\theta$ , we get:

$$
\ell \left(\theta_ {\text {v a l}}; d\right) \approx \ell (\theta ; d) + \nabla_ {\theta} \ell (\theta ; d) ^ {\top} \left(\theta_ {\text {v a l}} - \theta\right). \tag {16}
$$

Then, rearranging terms gets:

$$
\ell (\theta ; d) - \ell \left(\theta_ {\text {v a l}}; d\right) \approx - \nabla_ {\theta} \ell (\theta ; d) ^ {\top} \left(\theta_ {\text {v a l}} - \theta\right). \tag {17}
$$

Now assume $\theta_{\mathrm{val}} = \theta - \eta \nabla_{\theta} \mathcal{L}(\theta; \mathcal{D}_{\mathrm{val}})$ , where $\eta > 0$ is the learning rate. Substituting this into the equation yields:

$$
\begin{array}{l} \ell (\theta ; d) - \ell \left(\theta_ {\text {v a l}}; d\right) \approx \eta \cdot \nabla_ {\theta} \ell (\theta ; d) ^ {\top} \nabla_ {\theta} \mathcal {L} (\theta ; \mathcal {D} _ {\text {v a l}}) (18) \\ \propto \nabla_ {\theta} \ell (\theta ; d) ^ {\top} \nabla_ {\theta} \mathcal {L} (\theta ; \mathcal {D} _ {\text {v a l}}) (19) \\ = I \left(d; \pi_ {\theta}; \mathcal {D} _ {\text {v a l}}\right). (20) \\ \end{array}
$$

Hence, the LossDiff defined in Eq. (8) is positively correlated to the IF defined in Eq. (4).

The formal justification assumes that the validation-aligned model $\pi_{\theta_{\mathrm{val}}}$ is obtained by performing a single gradient descent step from the current model $\pi_{\theta}$ on the alignment loss computed over the validation set. While this assumption does not precisely reflect the actual training procedure, it serves as a reasonable local approximation. In preference alignment methods, they all explicitly or implicitly have a KL divergence term in preference optimization objectives (Bai et al., 2022b; Rafailov et al., 2023). The KL regularization term constrains both the $\pi_{\theta}$ and the $\pi_{\theta_{\mathrm{val}}}$ to remain close to the reference model in parameter space. Since both $\theta$ and $\theta_{\mathrm{val}}$ lie in a small neighborhood around the same reference model, it is reasonable to assume that $\theta_{\mathrm{val}}$ can be approximated by a single gradient descent step from $\theta$ on the preference loss. This justifies the assumption used in Lemma B.1.

# B.3 FORMAL ANALYSIS OF THE RELIABILITY OF MEDIUM-IF DATA SELECTION

We demonstrate that the reliability of selecting high-IF data decreases as the quality of the validation data decreases. We provide the derivation pipeline as follows:

Suppose the validation dataset is corrupted w.p. $\eta$ . Then, the expected validation gradient $v$ consists of the clean $(c)$ and noisy $(n)$ parts, following $g_{v} = (1 - \eta)g_{c} + \eta g_{n}$ . For a training sample $i$ with the gradient $g_{i}$ , we have its influence weight as

$$
\omega_ {i} = - g _ {v} ^ {\top} g _ {i} = - (1 - \eta) g _ {c} ^ {\top} g _ {i} - \eta g _ {n} ^ {\top} g _ {i}, \tag {21}
$$

which can be further written as $\omega_{i} = \omega_{i}^{*} + \delta_{i}$ , with $\omega_{i}^{*}$ the clean weight and $\delta_{i} = -\eta (g_{n} - g_{c})^{\top}g_{i}$ the bias term. Assuming that $g_{n} - g_{c}$ is independent on $g_{i}$ , with zero mean and isotropic variance $\sigma_n^2 I$ , then we have $\mathrm{Var}(\delta_i) = \eta^2\sigma_n^2 ||g_i||^2$ and $\mathrm{Var}(\omega_i) = \sigma_w^2 +\tau^2$ , with $\sigma_w^2 = \mathrm{Var}(\omega_i)$ and $\tau^2 = \mathrm{Var}(\delta_i)$ . Accordingly, we have the expected correlation between $\omega^{*}$ and $\omega$ as

$$
\rho = \frac {\operatorname {C o v} \left(\omega_ {i} ^ {*} , \omega_ {i}\right)}{\sqrt {\operatorname {V a r} \left(\omega_ {i} ^ {*}\right) \operatorname {V a r} \left(\omega_ {i}\right)}} = \sqrt {\sigma_ {w} ^ {2} / \sigma_ {w} ^ {2} + \tau^ {2}}. \tag {22}
$$

As observed, when the corruption rate $\eta$ increases, the correlation $\rho$ between the true and observed scores decreases, leading to a lower probability $p(i\in \mathcal{T}_{\mathrm{true}}(k)|i\in \mathcal{T}_{\mathrm{obs}}(k))$ . Hence, the top- $k$ sampling strategy becomes less reliable under high noise levels. Similar derivations hold for bottom- $k$ sampling, making middle- $k$ sampling tend to be more reliable.

![](images/60b9b11df7c63f2bf340d1fd8ef1a5329d63dca7d10f09898e6a4181b9772d6f.jpg)

![](images/caeaa91c05e4f5b7bcab09b486f4db105cffc25df08a695d04476b4ade1faac5.jpg)

![](images/f23c78fbed3d074fd1ba60245957a0fbe733b5a951058414c713cbf150c2f9d9.jpg)

![](images/910d9831890c452e9c87005f7c1803688e2a7e05d74625ab6df25c2cf5255a00.jpg)

![](images/aafd1e4a621d4eecb4945dede23fd2c2ae298d33a4cafd69e48ba1e0cb0f7dda.jpg)

![](images/e369264b813e0b8171e0c77b0f558758dba73e4aa2fae1315a4eda82a21499b9.jpg)  
Figure 8: Analysis of IF-based data partition with overlapping splits on Qwen3-0.6B-Base and Llama-3.2-1B. From Left to Right: Trainin DPO loss, evaluation DPO loss and evaluation reward margin. Subsets of {small, medium, large} $-60\%$ are denoted by {blue, orange, green}, respectively, while different line styles indicate IF values computed using different epoch checkpoints. Previous analysis refers to Section 3.2 and Figure 1.

Table 7: Further Overlap Coefficient analysis on epoch- $\{3,4,5\}$ DPO checkpoints to assess the overlap between two selected sets.   

<table><tr><td>Overlap Coefficient</td><td colspan="3">LossDiff vs. IF</td><td colspan="3">IRM vs. IF</td><td colspan="3">LossDiff-IRM vs. IF</td></tr><tr><td>Models</td><td>Epoch 3 ckpt</td><td>Epoch 4 ckpt</td><td>Epoch 5 ckpt</td><td>Epoch 3 ckpt</td><td>Epoch 4 ckpt</td><td>Epoch 5 ckpt</td><td>Epoch 3 ckpt</td><td>Epoch 4 ckpt</td><td>Epoch 5 ckpt</td></tr><tr><td>Qwen3-0.6B-Base</td><td>0.6593</td><td>0.6343</td><td>0.6340</td><td>0.6153</td><td>0.5983</td><td>0.6000</td><td>0.6917</td><td>0.6770</td><td>0.6747</td></tr><tr><td>Llama-3.2-1B</td><td>0.6319</td><td>0.6299</td><td>0.6292</td><td>0.5645</td><td>0.5512</td><td>0.5499</td><td>0.6687</td><td>0.6643</td><td>0.6673</td></tr></table>

# C ADDITIONAL ANALYSIS

# C.1 MORE ANALYSIS OF IF ON QWEN3-0.6B-BASE AND LLAMA-3.2-1B

As a supplement to Sec 3.2, we investigate whether introducing more medium-IF data into the small-IF and large-IF subsets can mitigate the adverse effects of extreme IF values. To this end, we adopt overlapping splits, dividing the data into large-60%, medium-60%, and small-60% subsets based on their IF scores, where the small-60% and large-60% subsets partially overlap with the medium-60% subset. Figure 8 shows the training dynamics of such overlapping data partition on Qwen3-0.6B-Base and Llama-3.2-1B. We observe similar phenomena shown as non-overlapping splits in Figure 1: small-IF data continues to be uninformative and large-IF data still drives overfitting. This suggests that extremely small- or large-IF pairs are detrimental, as even introducing smoother overlaps fails to mitigate their negative effects.

# C.2 MORE ANALYSIS OF CORRELATION

As a supplement to Figure 2 and Table 2, which analyze the epoch-1,2 checkpoints of Qwen3-0.6B-Base and Llama-3.2-1B, Figure 9 and Table 7 present the results for the remaining epoch-3,4,5 checkpoints. We observe that as training progresses, the correlation between IRM and IF decreases more sharply than that between LossDiff and IF. For example, at epoch-5 of Llama-3.2-1B, the Pearson coefficient between IRM and IF drops to 0.0636. Nevertheless, the Overlap Coefficients of LossDiff-IRM remain consistently above 0.65, indicating a relatively high level of agreement with the exact IF-based selection and exceeding those of LossDiff or IRM alone. This supports our design choice: the errors of LossDiff and IRM in approximating IF are diverse and may partially offset each other, so combining them yields a selection that more closely matches the exact IF-based criterion.

![](images/6538078a57fbd9bd15dc295e73aea50a87809e7c0ddf7f23b4c2d37e72c147ac.jpg)

![](images/0b3fc17eeda0cf38dfe91213953db168db6deafeaf49d9119fc0a19549bd38e1.jpg)

![](images/de33aeee4c397dc6ec5622e9f5fbcc6f8930e3f35d7f850f0c60d9e2e3971ead.jpg)

![](images/13408f15335c1797bd4a0abbcdbd966a8c3578dfc55a5f53d9df24d93ae35a51.jpg)

![](images/69fd9152e947ff5d9a368c6bda7ea166f0500ba55aea253e20566ce768190db8.jpg)

![](images/51611371c0b8427c9561c45919be7d0e16ece6405d6f059cedbe28a2912ce5bf.jpg)

![](images/fa5c1e8bac427c20b93c11153f86b3e53631474c821b33405eed20047e1d35da.jpg)

![](images/338be2a3eb7ad89a7c9bc56252c963e84d39500ee6521441c5d03a3c7e0cfb94.jpg)

![](images/8708cc6fd92abafe504abf6e37411cf3436c8658d092f70c9130ecc7ed3a5b7e.jpg)

![](images/68a5dd894da45feb77bb7f60960de7232df08166842f96dd5bd80a534f4e50b0.jpg)

![](images/7b4d7429de40de42b61b39209277bebacc1896c81d1c72ad5789748214e2b0a0.jpg)

![](images/3828d1cb32a654a3e9fe98df6ea846465b1378ae29f10a62a60578548b7f3df1.jpg)  
Figure 9: Further correlation analysis on epoch- $\{3,4,5\}$ checkpoints of Qwen3-0.6B-Base and Llama-3.2-1B. First Row: correlation between LossDiff and IF on Qwen3-0.6B-Base. Second Row: correlation between IRM and IF on Qwen3-0.6B-Base. Third Row: correlation between LossDiff and IF on Llama-3.2-1B. Fourth Row: correlation between IRM and IF on Llama-3.2-1B.

# D MORE EXPERIMENTAL DETAILS

# D.1 DATASET DETAILS

The details of the datasets used in this work is introduced as follows:

Table 8: Statistics of the datasets used in this work.   

<table><tr><td rowspan="2">Dataset</td><td rowspan="2">Purpose</td><td colspan="3">#Instances</td><td rowspan="2">Unit</td></tr><tr><td>Train</td><td>Val</td><td>Eval</td></tr><tr><td>UltraChat-200K</td><td>SFT</td><td>207,865</td><td>-</td><td>23,110</td><td>Dialogues</td></tr><tr><td>UltraFeedback-Binarized</td><td>Pref. Train</td><td>48,908</td><td>12,227</td><td>-</td><td>Pairs</td></tr><tr><td>UltraFeedback Test set</td><td>Evaluation</td><td>-</td><td>-</td><td>1,000</td><td>Pairs</td></tr><tr><td>AlpacaEval</td><td>Evaluation</td><td>-</td><td>-</td><td>805</td><td>Prompts</td></tr><tr><td>Vicuna-Bench</td><td>Evaluation</td><td>-</td><td>-</td><td>80</td><td>Prompts</td></tr><tr><td>Arena-Hard</td><td>Evaluation</td><td>-</td><td>-</td><td>500</td><td>Prompts</td></tr></table>

- UltraChat-200K $^{1}$ (Tunstall et al., 2024): This is a heavily filtered subset version of UltraChat (Ding et al., 2023), which was originally used for training ZePhyr-7B- $\beta$ model. The filtering process removes dialogues containing grammatical errors or assistant responses with phrases such as "I do not have emotions" or "I don't have opinions." After filtering, training set of UltraChat-200K contains 207,865 multi-turn dialogues generated by ChatGPT, covering a wide range of topics. Currently, it is widely adopted for supervised fine-tuning (SFT) of LLMs in research community (Ko et al., 2024; Zhang et al., 2024b). We also use this dataset to perform SFT on LLMs as preparation for subsequent preference alignment.   
- UltraFeedback-Binarized $^2$ (Cui et al., 2023): This is a preprocessed pairwise version of the UltraFeedback $^3$ dataset, designed for LLM preference alignment. The dataset contains 64k prompts collected from diverse sources. For each prompt, four responses are generated by different LLMs and then evaluated by GPT-4 along four axes: instruction-following, truthfulness, honesty, and helpfulness. To construct preference pairs of the UltraFeedback-Binarized, the response with the highest overall score is selected as the "chosen" response, while one of the remaining three is randomly selected as the "rejected" response. We perform stratified sampling based on the GPT-4 score difference between chosen and rejected responses, holding out $20\%$ of the training split as a validation set, using the remaining $80\%$ as our full training set in this work. The resulting dataset contains 48,908 training pairs and 12,227 validation pairs.   
- UltraFeedback Test Set (Cui et al., 2023): This test set is provided alongside the UltraFeedback-Binarized dataset and constructed using the same preprocessing procedure. It contains 2,000 high-quality preference pairs. To reduce the cost of LLM-based evaluation in our experiments, we randomly sample 1,000 pairs from this set to form the UltraFeedback evaluation dataset used in this paper. To reduce the cost of LLM-as-a-Judge (Zheng et al., 2023a) evaluation, we randomly sample 1,000 pairs from this set to construct the UltraFeedback benchmark used in this work.   
- AlpacaEval $^4$ (Li et al., 2023): This is a lightly modified version of the AlpacaFarm (Dubois et al., 2023) evaluation set, containing 805 challenging prompts spanning a wide range of topics. Following previous studies (Ko et al., 2024; Gao et al., 2025), we employ AlpacaEval to evaluate the instruction-following capability of the trained LLMs in this paper.   
- Vicuna-Bench (Chiang et al., 2023): This is a dataset containing 80 diverse questions originally used to evaluate the Vicuna series of LLMs. Following previous work (Pattnaik et al., 2024; Ko et al., 2024), we adopt it to evaluate the open-ended question-answering ability of the model.   
- **Area-Hard** (Li et al., 2024): This is a benchmark containing 500 challenging prompts curated by BenchBuilder, which utilizes LLM judges to estimate human preferences.

The statistics information of above datasets used in this paper is summarized in Table 8.

Table 9: Training Setup Details.   

<table><tr><td>Stage</td><td>Hyperparameter</td><td>Llama-3.1-8B</td><td>Qwen3-8B-Base</td><td>Pythia-410M</td><td>Pythia-1.4B</td><td>Pythia-2.8B</td></tr><tr><td rowspan="6">SFT</td><td>Learning rate</td><td></td><td></td><td>2e-5</td><td></td><td></td></tr><tr><td>Optimizer</td><td></td><td></td><td>AdamW</td><td></td><td></td></tr><tr><td>Scheduler</td><td></td><td></td><td>Cosine</td><td></td><td></td></tr><tr><td># Epoch</td><td></td><td></td><td>1</td><td></td><td></td></tr><tr><td>Batch Size</td><td>8</td><td>8</td><td>64</td><td>32</td><td>8</td></tr><tr><td>Gradient accumulations</td><td>8</td><td>8</td><td>1</td><td>2</td><td>8</td></tr><tr><td rowspan="10">Alignment</td><td>Learning rate</td><td colspan="3">2e-4</td><td colspan="2">5e-7</td></tr><tr><td>Optimizer</td><td></td><td></td><td>AdamW</td><td></td><td></td></tr><tr><td>Scheduler</td><td></td><td></td><td>Linear</td><td></td><td></td></tr><tr><td># Epoch</td><td></td><td></td><td>2</td><td></td><td></td></tr><tr><td>Batch Size</td><td>16</td><td>16</td><td>32</td><td>8</td><td>2</td></tr><tr><td>Gradient accumulations</td><td>1</td><td>1</td><td>1</td><td>4</td><td>16</td></tr><tr><td>β</td><td></td><td></td><td>0.1 (DPO) / 0.1 (SLiC)</td><td></td><td></td></tr><tr><td>rLoRA</td><td>32</td><td>32</td><td></td><td>-</td><td></td></tr><tr><td>αLoRA</td><td>32</td><td>32</td><td></td><td>-</td><td></td></tr><tr><td>drop_outLoRA</td><td>32</td><td>32</td><td></td><td>-</td><td></td></tr></table>

Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, please finally rate the response on a scale of 1 to 10 by strictly following this format: “[[rating]]”, for example: “Rating: [[5]]”.

```txt
[Question] {question} 
```

```txt
[The Start of Assistant's Answer] {response} [The End of Assistant's Answer] 
```

Figure 10: Pointwise single-answer grading prompt to compute metric of "Single".

# D.2 TRAINING DETAILS

We conduct experiments using various LLM families, including Llama-3.1-8B (Vavekanand & Sam, 2024), Qwen3-8B-Base (Yang et al., 2025) and the Pythia series (Pythia-2.8B/1.4B/410M) (Biderman et al., 2023). Due to GPU limit, Llama-3.1-8B and Qwen3-8B-Base are trained using LoRA with $r_{\mathrm{LoRA}} = 32$ , $\alpha_{\mathrm{LoRA}} = 32$ and drop_out = 0.05, whereas the Pythia models are trained in a full-parameter setting. As described in the previous section, we first perform one epoch of SFT on each model based on UltraChat-200K dataset to initialize the alignment learning.

We then apply two preference alignment algorithms, i.e, DPO and SLiC, to validate the effectiveness of our proposed LossDiff-IRM. For both DPO and SLiC, we train for two epochs with the AdamW optimizer and a linear learning rate scheduler. The batch sizes and gradient accumulation steps are set to $\{16, 16, 32, 8, 2\}$ and $\{1, 1, 1, 4, 16\}$ for the five models, respectively. The hyperparameter of KL permalty $\beta$ in DPO and SLiC is set 0.1 for both DPO and SLiC following previous work (Ko et al., 2024). All experiments are conducted using bffloat16 dtype in our experiments. All experiments are conducted on two NVIDIA H100-80GB GPU using the Hugging Face TRL library. All training hyperparameters refer to Table 9

Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: “[[A]]” if assistant A is better, “[[B]]” if assistant B is better, and “[[C]]” for a tie.

[User Question]

{question}

[The Start of Assistant A's Answer]

{response_a}

[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]

{response_b}

[The End of Assistant B's Answer]

Figure 11: Pairwise comparison prompt to compute metric of "WinRate vs. SFT".

# D.3 EVALUATION DETAILS

To evaluate the aligned LLMs, we use the vllm $^7$ library to accelerate inference and generate responses with sampling temperature set to 1.0, top- $p$ of 0.95, and a maximum generation length of 512 tokens to control the generation length. For LLM-as-a-judge evaluation, we adopt GLM-4-Plus $^8$ Pythia experiments, while for Llama-3.1-8B and Qwen3-8B-Base we adopt the open-source Qwen3-32B to reduce API token costs. We adopt two types of prompting strategies: (1) a pointwise single-answer grading prompt, which yields the Single Score, and (2) a pairwise comparison prompt, which produces the Win Rate vs. SFT. The temperature of the judge is set to 0.0 for both two metrics. The prompt templates for both evaluation metrics are shown in Fig. 10 and Fig. 11. The WinRate is computed by assigning a weight of 1 to wins, 0.5 to ties, and 0 to losses. Formally:

$$
\text {W i n R a t e} = \frac {n _ {\text {w i n}} + 0 . 5 \times n _ {\text {t i e}}}{n _ {\text {w i n}} + n _ {\text {t i e}} + n _ {\text {l o s s}}}, \tag {23}
$$

where $n_{\mathrm{win}}$ , $n_{\mathrm{tie}}$ , and $n_{\mathrm{loss}}$ denote the number of wins, ties, and losses, respectively. To mitigate position bias, we repeat the pairwise evaluation with swapped answer orders and report the averaged Win Rate. For the GPT-4 and RM baselines, high-quality preference pairs are selected based on GPT-4 score differences from UltraFeedback and reward differences computed by the OpenAssistant reward model<sup>9</sup>, respectively.

We compare our LossDiff-IRM with several data-centric preference alignment methods, including:

- CurriDPO (Pattnaik et al., 2024) is a curriculum learning-based method, which orders preference pairs to organize curriculum learning based on various creteria, such as GPT4 score (CurriDPO-GPT4) and reward model score (CurriDPO-Reward Model).

$^{7}$ https://docs.vllm.ai/en/latest/   
$^{8}$ https://bigmodel.cn/   
<sup>9</sup>https://huggingface.co/OpenAssistant/oasst-rm-2.1-pythia-1.4b-epoch-2.5

![](images/235a8913941e02878b755c5b748367a9b2c0580ed94a800579f36ea3cee8dfaa.jpg)

![](images/a8345123fdb0859f0e27214705fc0466f687b73a3153863f2e28afc5c47f9b5b.jpg)

![](images/e1b42f9437389c1e56e8c00d21f5054ff073465151ddb54c7c708553342f7b20.jpg)

![](images/db6200224255fa6a1ed67eb988e16ea32ac3504299bb1991516f57a2517948e1.jpg)

![](images/82f3abde1d489bf50d855fdcf182fe381a29fa2fde1db88ca503d726935fa460.jpg)

![](images/81fee957d73cdda3b86b58b29ecaa097eacfb8c7ffdd48bb7f626a7eba22fcd9.jpg)

![](images/dbb2fbdf3683ec9ae9977b14639a7c6777a35a93481eef6698e2c2c1aeb41fc9.jpg)

![](images/dedb53e6ed36370ab9c2f20793d5c19de7d60fb0b003a5bf30b84ee3f4b73cbf.jpg)  
Figure 12: Ablation study on Single Score. Comparison of LossDiff-IRM and its ablated variants that select data relying solely on LossDiff ("w/ LossDiff") or solely on IRM ("w/ IRM"). Top: Training with DPO. Bottom: Training with SLiC. The ablation of WinRate is provided in Figure 3.

Table 10: Concrete performance of ablation study of LossDiff-IRM with DPO, which is corresponding to Figure 3 and Figure 12.   

<table><tr><td rowspan="2">LLM</td><td rowspan="2">DPO</td><td rowspan="2">Dataset Ratio</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td rowspan="3">Llama-3.1-8B</td><td>LossDiff-IRM</td><td>64%</td><td>6.54</td><td>83.97</td><td>6.84</td><td>87.08</td><td>7.06</td><td>86.88</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>6.34</td><td>82.42</td><td>6.49</td><td>84.36</td><td>6.47</td><td>79.69</td></tr><tr><td>w/ IRM</td><td>80%</td><td>5.72</td><td>76.92</td><td>5.80</td><td>77.25</td><td>5.97</td><td>76.88</td></tr><tr><td rowspan="3">Qwen3-8B-Base</td><td>LossDiff-IRM</td><td>64%</td><td>8.05</td><td>67.32</td><td>8.36</td><td>71.52</td><td>8.72</td><td>67.19</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>7.89</td><td>64.71</td><td>8.26</td><td>68.10</td><td>8.66</td><td>65.62</td></tr><tr><td>w/ IRM</td><td>80%</td><td>7.61</td><td>61.73</td><td>7.94</td><td>63.88</td><td>8.22</td><td>59.38</td></tr><tr><td rowspan="3">Pythia-2.8B</td><td>LossDiff-IRM</td><td>64%</td><td>4.90</td><td>79.62</td><td>5.30</td><td>76.03</td><td>5.74</td><td>82.50</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>4.74</td><td>76.83</td><td>5.22</td><td>72.44</td><td>5.71</td><td>81.01</td></tr><tr><td>w/ IRM</td><td>80%</td><td>4.85</td><td>75.40</td><td>5.12</td><td>72.38</td><td>5.64</td><td>73.12</td></tr><tr><td rowspan="3">Pythia-1.4B</td><td>LossDiff-IRM</td><td>64%</td><td>4.23</td><td>78.49</td><td>4.49</td><td>76.43</td><td>5.28</td><td>76.88</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>4.09</td><td>75.20</td><td>4.48</td><td>75.75</td><td>4.99</td><td>75.62</td></tr><tr><td>w/ IRM</td><td>80%</td><td>4.06</td><td>74.22</td><td>4.35</td><td>74.41</td><td>4.86</td><td>72.50</td></tr><tr><td rowspan="3">Pythia-410M</td><td>LossDiff-IRM</td><td>64%</td><td>3.30</td><td>86.14</td><td>3.30</td><td>85.16</td><td>3.80</td><td>85.62</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>3.07</td><td>80.64</td><td>3.11</td><td>82.21</td><td>3.54</td><td>80.63</td></tr><tr><td>w/ IRM</td><td>70%</td><td>3.11</td><td>82.58</td><td>3.17</td><td>82.96</td><td>3.73</td><td>85.00</td></tr></table>

- $M_{\mathrm{AP}}$ (Huang et al., 2025) is a margin-based preference data selection metric, called alignment potential, which integrates both explicit and implicit reward margins to quantify preference data.   
- RS-DPO (Khaki et al., 2024) combines rejection sampling (RS) with DPO to generate high-quality preference data for DPO training. RS-DPO requires an external reward model to quantify preference pairs during rejection sampling.

# E ADDITIONAL EXPERIMENTAL RESULTS

# E.1 ABLATION STUDY: SINGLE SCORE

As a supplement to Figure 3, Figure 12 reports the Single Score for LossDiff-IRM and its two ablated variants: "w/ LossDiff" and "w/ IRM", which select data depending on LossDiff or IRM alone. Similar to the Win Rate results in Figure 3, the full LossDiff-IRM consistently outperforms its ablations. This results corroborates the higher Overlap Coefficients of LossDiff-IRM shown in Table 2 and Table 7, indicating that the combination of the two scoring functions provides a more reliable criterion for data selection than either one alone. Furthermore, Table 10 and Table 11 summarize the concrete performance of ablation studies with DPO and SLiC respectively.

Table 11: Concrete performance of ablation studt of LossDiff-IRM with SLiC, which is corresponding to Figure 3 and Figure 12.   

<table><tr><td rowspan="2">LLM</td><td rowspan="2">SLiC</td><td rowspan="2">Dataset Ratio</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td rowspan="3">Llama-3.1-8B</td><td>LossDiff-IRM</td><td>64%</td><td>5.94</td><td>79.51</td><td>5.84</td><td>78.84</td><td>5.85</td><td>76.56</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>5.66</td><td>76.44</td><td>5.76</td><td>77.58</td><td>5.33</td><td>70.94</td></tr><tr><td>w/ IRM</td><td>80%</td><td>5.36</td><td>72.73</td><td>5.34</td><td>72.64</td><td>6.11</td><td>74.37</td></tr><tr><td rowspan="3">Qwen3-8B-Base</td><td>LossDiff-IRM</td><td>64%</td><td>7.87</td><td>64.40</td><td>8.11</td><td>67.58</td><td>8.44</td><td>61.12</td></tr><tr><td>w/ LossDiff</td><td>64%</td><td>7.82</td><td>62.42</td><td>8.12</td><td>65.27</td><td>8.28</td><td>58.13</td></tr><tr><td>w/ IRM</td><td>80%</td><td>7.55</td><td>59.62</td><td>7.82</td><td>62.11</td><td>8.36</td><td>55.63</td></tr><tr><td rowspan="3">Pythia-2.8B</td><td>LossDiff-IRM</td><td>64%</td><td>4.82</td><td>76.36</td><td>5.02</td><td>68.85</td><td>5.47</td><td>74.38</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>4.51</td><td>71.01</td><td>4.81</td><td>66.48</td><td>5.30</td><td>70.63</td></tr><tr><td>w/ IRM</td><td>80%</td><td>4.53</td><td>71.74</td><td>4.84</td><td>66.79</td><td>5.25</td><td>67.50</td></tr><tr><td rowspan="3">Pythia-1.4B</td><td>LossDiff-IRM</td><td>64%</td><td>4.14</td><td>74.25</td><td>4.39</td><td>72.69</td><td>4.88</td><td>71.25</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>3.78</td><td>67.87</td><td>4.07</td><td>68.06</td><td>4.78</td><td>66.25</td></tr><tr><td>w/ IRM</td><td>80%</td><td>3.89</td><td>70.29</td><td>4.17</td><td>67.29</td><td>4.74</td><td>66.87</td></tr><tr><td rowspan="3">Pythia-410M</td><td>LossDiff-IRM</td><td>64%</td><td>3.30</td><td>86.14</td><td>3.30</td><td>85.16</td><td>3.80</td><td>85.62</td></tr><tr><td>w/ LossDiff</td><td>80%</td><td>2.95</td><td>75.20</td><td>2.97</td><td>76.53</td><td>3.71</td><td>72.50</td></tr><tr><td>w/ IRM</td><td>70%</td><td>2.97</td><td>78.54</td><td>3.08</td><td>79.39</td><td>3.69</td><td>77.50</td></tr></table>

![](images/058350ce572bb40abff148f0c9941660fafd6f90310b9c2aa2890b4563f76544.jpg)  
Figure 13: Visualization of layer-wise IF value computed on Pythia-410M.

# E.2 MORE VISUALIZATION OF IF

As a supplement to Figure 7, Figure 13 visualizes additional layer-wise IF values computed on the Pythia-410M model using the full UltraFeedback training and validation sets. Consistent with earlier observations, no single layer dominates the IF values, suggesting that approximating IF using gradients from only one or a few layers is not reliable and motivating the need for exploring effective correlated approximation proxies such as our LossDiff-IRM.

# E.3 RESULTS OF DIRECT TRAINING ON TRAIN, VAL, OR TRAIN+VAL SETS

Since this work introduces an additional validation set, a natural question is how models perform when trained directly on this validation set or on the union of training and validation sets. As a supplement, Table 12 reports the results of models trained on the training set, validation set, and the combined training + validation set, under both DPO and SLiC. We observe that none of these settings clearly outperforms the others, despite differences in dataset size. This highlights that existing datasets such as UltraFeedback contain a substantial amount of low-quality data, so randomly

Table 12: Results of training on training, validation, or training + validation sets, respectively.   

<table><tr><td rowspan="2">LLM</td><td rowspan="2">Training Data</td><td rowspan="2">Method</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td rowspan="8">Llama-3.1-8B</td><td>Val</td><td>DPO</td><td>5.28</td><td>72.77</td><td>5.34</td><td>73.26</td><td>5.83</td><td>73.44</td></tr><tr><td>Train + Val</td><td>DPO</td><td>5.50</td><td>75.16</td><td>5.47</td><td>73.24</td><td>5.50</td><td>71.95</td></tr><tr><td>Train</td><td>DPO</td><td>5.77</td><td>77.61</td><td>5.87</td><td>78.41</td><td>6.04</td><td>73.75</td></tr><tr><td>Train</td><td>DPO + LossDiff-IRM</td><td>6.54</td><td>83.97</td><td>6.84</td><td>87.08</td><td>7.06</td><td>86.88</td></tr><tr><td>Val</td><td>SLiC</td><td>5.19</td><td>72.50</td><td>5.16</td><td>72.39</td><td>5.29</td><td>67.50</td></tr><tr><td>Train + Val</td><td>SLiC</td><td>5.03</td><td>67.41</td><td>5.07</td><td>69.82</td><td>5.15</td><td>66.56</td></tr><tr><td>Train</td><td>SLiC</td><td>5.09</td><td>70.72</td><td>5.13</td><td>72.13</td><td>5.40</td><td>71.88</td></tr><tr><td>Train</td><td>SLiC + LossDiff-IRM</td><td>5.94</td><td>79.51</td><td>5.84</td><td>78.84</td><td>5.85</td><td>76.56</td></tr><tr><td rowspan="8">Qwen3-8B-Base</td><td>Val</td><td>DPO</td><td>7.83</td><td>61.73</td><td>8.07</td><td>67.81</td><td>8.36</td><td>65.33</td></tr><tr><td>Train + Val</td><td>DPO</td><td>7.72</td><td>62.01</td><td>7.88</td><td>63.77</td><td>8.18</td><td>52.50</td></tr><tr><td>Train</td><td>DPO</td><td>7.64</td><td>61.41</td><td>7.92</td><td>63.85</td><td>8.21</td><td>62.14</td></tr><tr><td>Train</td><td>DPO + LossDiff-IRM</td><td>8.05</td><td>67.32</td><td>8.36</td><td>71.52</td><td>8.72</td><td>67.19</td></tr><tr><td>Val</td><td>SLiC</td><td>7.71</td><td>60.62</td><td>8.07</td><td>64.59</td><td>8.38</td><td>58.44</td></tr><tr><td>Train + Val</td><td>SLiC</td><td>7.56</td><td>58.44</td><td>7.78</td><td>60.93</td><td>8.22</td><td>60.59</td></tr><tr><td>Train</td><td>SLiC</td><td>7.55</td><td>59.54</td><td>7.61</td><td>59.71</td><td>8.05</td><td>54.69</td></tr><tr><td>Train</td><td>SLiC + LossDiff-IRM</td><td>7.87</td><td>64.40</td><td>8.11</td><td>67.58</td><td>8.44</td><td>61.12</td></tr><tr><td rowspan="8">Pythia-2.8B</td><td>Val</td><td>DPO</td><td>4.63</td><td>70.88</td><td>4.80</td><td>64.51</td><td>5.49</td><td>69.37</td></tr><tr><td>Train + Val</td><td>DPO</td><td>4.54</td><td>71.39</td><td>4.86</td><td>63.67</td><td>5.35</td><td>66.25</td></tr><tr><td>Train</td><td>DPO</td><td>4.60</td><td>70.53</td><td>4.95</td><td>67.50</td><td>5.35</td><td>67.50</td></tr><tr><td>Train</td><td>DPO + LossDiff-IRM</td><td>4.90</td><td>79.62</td><td>5.30</td><td>76.03</td><td>5.74</td><td>82.50</td></tr><tr><td>Val</td><td>SLiC</td><td>4.42</td><td>67.70</td><td>4.71</td><td>62.11</td><td>4.89</td><td>61.88</td></tr><tr><td>Train + Val</td><td>SLiC</td><td>4.33</td><td>64.29</td><td>4.63</td><td>57.49</td><td>4.84</td><td>56.25</td></tr><tr><td>Train</td><td>SLiC</td><td>4.36</td><td>67.46</td><td>4.48</td><td>61.66</td><td>4.90</td><td>65.00</td></tr><tr><td>Train</td><td>SLiC + LossDiff-IRM</td><td>4.82</td><td>76.36</td><td>5.02</td><td>68.85</td><td>5.47</td><td>74.38</td></tr><tr><td rowspan="8">Pythia-1.4B</td><td>Val</td><td>DPO</td><td>3.69</td><td>66.45</td><td>4.06</td><td>66.22</td><td>4.65</td><td>65.65</td></tr><tr><td>Train + Val</td><td>DPO</td><td>3.80</td><td>65.50</td><td>4.01</td><td>64.30</td><td>4.69</td><td>65.62</td></tr><tr><td>Train</td><td>DPO</td><td>3.70</td><td>65.88</td><td>3.99</td><td>66.17</td><td>4.71</td><td>64.38</td></tr><tr><td>Train</td><td>DPO + LossDiff-IRM</td><td>4.23</td><td>78.49</td><td>4.49</td><td>76.43</td><td>5.28</td><td>76.88</td></tr><tr><td>Val</td><td>SLiC</td><td>3.76</td><td>66.75</td><td>4.02</td><td>63.33</td><td>4.64</td><td>59.38</td></tr><tr><td>Train + Val</td><td>SLiC</td><td>3.68</td><td>63.67</td><td>3.98</td><td>63.12</td><td>4.45</td><td>59.38</td></tr><tr><td>Train</td><td>SLiC</td><td>3.66</td><td>63.58</td><td>3.98</td><td>63.68</td><td>4.67</td><td>60.00</td></tr><tr><td>Train</td><td>SLiC + LossDiff-IRM</td><td>4.14</td><td>74.25</td><td>4.39</td><td>72.69</td><td>4.88</td><td>71.25</td></tr><tr><td rowspan="8">Pythia-410M</td><td>Val</td><td>DPO</td><td>2.72</td><td>72.57</td><td>2.77</td><td>73.04</td><td>3.74</td><td>72.50</td></tr><tr><td>Train + Val</td><td>DPO</td><td>2.77</td><td>73.62</td><td>2.80</td><td>73.85</td><td>3.31</td><td>73.75</td></tr><tr><td>Train</td><td>DPO</td><td>2.81</td><td>75.25</td><td>2.77</td><td>73.51</td><td>3.10</td><td>69.37</td></tr><tr><td>Train</td><td>DPO + LossDiff-IRM</td><td>3.30</td><td>86.14</td><td>3.30</td><td>85.16</td><td>3.80</td><td>85.62</td></tr><tr><td>Val</td><td>SLiC</td><td>2.68</td><td>71.13</td><td>2.73</td><td>71.74</td><td>3.51</td><td>66.25</td></tr><tr><td>Train + Val</td><td>SLiC</td><td>2.83</td><td>73.17</td><td>2.84</td><td>73.60</td><td>3.21</td><td>63.12</td></tr><tr><td>Train</td><td>SLiC</td><td>2.81</td><td>73.80</td><td>2.82</td><td>73.91</td><td>3.31</td><td>71.25</td></tr><tr><td>Train</td><td>SLiC + LossDiff-IRM</td><td>3.07</td><td>80.08</td><td>3.09</td><td>84.39</td><td>3.83</td><td>79.36</td></tr></table>

Table 13: Performance of introducing more validation data. The validation set is extended by introducing validation set from OASST (Köpf et al., 2023) and GoldenHH (Cai et al., 2023).   

<table><tr><td rowspan="2">LLM</td><td rowspan="2">Validation Dataset</td><td rowspan="2">DPO</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td rowspan="4">Pythia-2.8B</td><td>N/A</td><td>Full Data</td><td>4.60</td><td>70.53</td><td>4.95</td><td>67.50</td><td>5.35</td><td>67.50</td></tr><tr><td>Ultra</td><td>LossDiff-IRM</td><td>4.90</td><td>79.62</td><td>5.30</td><td>76.03</td><td>5.74</td><td>82.50</td></tr><tr><td>Ultra + OASST</td><td>LossDiff-IRM</td><td>4.88</td><td>78.71</td><td>5.11</td><td>74.16</td><td>5.85</td><td>76.88</td></tr><tr><td>Ultra + GoldenHH</td><td>LossDiff-IRM</td><td>4.99</td><td>80.07</td><td>5.28</td><td>74.06</td><td>5.89</td><td>74.38</td></tr><tr><td rowspan="4">Pythia-1.4B</td><td>N/A</td><td>Full Data</td><td>3.70</td><td>65.88</td><td>3.99</td><td>66.17</td><td>4.71</td><td>64.38</td></tr><tr><td>Ultra</td><td>LossDiff-IRM</td><td>4.23</td><td>78.49</td><td>4.49</td><td>76.43</td><td>5.28</td><td>76.88</td></tr><tr><td>Ultra + OASST</td><td>LossDiff-IRM</td><td>4.17</td><td>77.26</td><td>4.44</td><td>77.11</td><td>4.91</td><td>77.22</td></tr><tr><td>Ultra + GoldenHH</td><td>LossDiff-IRM</td><td>4.36</td><td>80.12</td><td>4.69</td><td>79.02</td><td>5.39</td><td>81.01</td></tr><tr><td rowspan="4">Pythia-410M</td><td>N/A</td><td>Full Data</td><td>2.81</td><td>75.25</td><td>2.77</td><td>73.51</td><td>3.10</td><td>69.37</td></tr><tr><td>Ultra</td><td>LossDiff-IRM</td><td>3.30</td><td>86.14</td><td>3.30</td><td>85.16</td><td>3.80</td><td>85.62</td></tr><tr><td>Ultra + OASST</td><td>LossDiff-IRM</td><td>3.11</td><td>84.77</td><td>3.19</td><td>85.24</td><td>3.96</td><td>86.25</td></tr><tr><td>Ultra + GoldenHH</td><td>LossDiff-IRM</td><td>3.25</td><td>84.62</td><td>3.28</td><td>86.71</td><td>3.73</td><td>83.75</td></tr></table>

splitting out a validation set or simply enlarging the training set by taking their union does not yield performance gains. In contrast, when applying our LossDiff-IRM data selection on the training set, performance improves significantly, further confirming that LossDiff-IRM effectively identifies the valuable preference data beneficial for current model alignment.

Table 14: Time cost analysis between RS-DPO and LossDiff-IRM.   

<table><tr><td rowspan="2">Trained Model</td><td rowspan="2"># Prompts</td><td colspan="3">RS-DPO</td><td>LossDiff-IRM</td></tr><tr><td>Time</td><td>Throughput (prompts/sec)</td><td>Time</td><td>Throughput (prompts/sec)</td></tr><tr><td>Llama-3.1-8B</td><td>48,908</td><td>4 h 34 min</td><td>2.97</td><td>2 h 14 min</td><td>6.08</td></tr><tr><td>Qwen3-8B-Base</td><td>48,908</td><td>4 h 50 min</td><td>2.81</td><td>2h 43 min</td><td>5.03</td></tr></table>

![](images/5c4d0040e3d8577230fcd1d8de166f0e5c967b3d3b97703fd16f19a2bbb5f077.jpg)

![](images/5381e7af8f4b8662ae530a5618eb0170fccd5ae5237f9e0ec8bd00aa1649801c.jpg)

![](images/629992782e65ffc95f134d738be28bbb193a6a87c247022a682bb3163fd672fd.jpg)

![](images/1cf762b12de19aabf995516cd3a46f4e70055985deea72fbffd9e2b369127151.jpg)  
Figure 14: Analysis of percentile thresholds $\xi_{\mathrm{small}}, \xi_{\mathrm{large}}, \tau_{\mathrm{small}}, \tau_{\mathrm{large}}$ of Qwen3-8B-Base. We vary $\xi_{\mathrm{small}} = (100 - \xi_{\mathrm{large}})$ and $\tau_{\mathrm{small}} = (100 - \tau_{\mathrm{large}})$ with in $\{0, 10, 20, 30\}$ . Analysis for Llama-3.1-8B is illustrated in Figure 6.

# E.4 IMPACT OF INTRODUCING MORE VALIDATION DATA

Since LossDiff-IRM relies on a validation set as a reference for data selection, Figure 4 has examined the effect of noisy validation sets. A remaining question is whether enlarging the validation set by incorporating data from multiple sources can further improve its effectiveness. As a supplement, Table 13 reports the performance of LossDiff-IRM when the original Ultra validation set is extended with additional data from OASST (Köpf et al., 2023) and GoldenHH (Cai et al., 2023), resulting in $\{\text{Ultra} + \text{OASST}\}$ and $\{\text{Ultra} + \text{GoldenHH}\}$ , each containing 22,227 preference pairs. We observe that extending Ultra with OASST or GoldenHH yields only marginal improvements on certain models or benchmarks, without consistent or significant gains. Notably, regardless of whether the validation set is Ultra, $\{\text{Ultra} + \text{OASST}\}$ , or $\{\text{Ultra} + \text{GoldenHH}\}$ , applying LossDiff-IRM consistently outperforms training on the full dataset. These results suggest that a large validation preference set is not strictly necessary for effective LossDiff-IRM selection. LossDiff-IRM remains certain robustness even when the validation set differs from the training distribution, as long as it provides a rough reference direction for distinguishing preference data quality.

# E.5 TIME COST ANALYSIS BETWEEN LOSSDIFF-IRM AND RS-DPO

High-quality preference data selection and generation are two types of data-centric methods. For example, RS-DPO (Khaki et al., 2024) focuses on generating new high-quality preference pairs through rejection sampling using the SFT model, whereas our LossDiff-IRM focuses on analyzing existing annotated preference pairs to identify valuable preference pairs. Specifically, RS-DPO requires an external reward model to evaluate the responses generated by the SFT model. Given $N$ prompts and $K$ sampled responses per prompt, RS-DPO needs to score $N \times K$ responses with the reward model in order to construct contrastive preference pairs. For LossDiff-IRM, it requires scoring all preference pairs with both the current model and an auxiliary model. For the same scale of $N$ preference pairs, LossDiff-IRM requires $N$ forward passes with the current model and $N$ forward passes with the auxiliary model, resulting in a total of $2N$ forward passes, where the two models share the same architecture and differ only in parameters. To facilitate a direct comparison, Table 14 reports the data processing time cost of RS-DPO (including data generation and rejection sampling) using the OpenAssistant-1.4B reward model with $K = 8$ , as well as the data-selection time of LossDiff-IRM. All experiments were conducted on a single H100-80GB GPU.

The dominant cost of RS-DPO comes from using the reward model to evaluate all $N \times K$ responses generated by the SFT model. Even using a relatively small 1.4B reward model, the time cost is actually higher than LossDiff-IRM. Therefore, the time cost of LossDiff-IRM is at least on par with RS-DPO, and even often smaller, especially when considering that RS-DPO scales with $K$ or uses a larger reward model.

![](images/55bddbc252dbf97b83c61022b57f46c8896acb006ae492f89b1f20f667d1ee3b.jpg)

![](images/05ff4426ad7be20a928302c1611953d17335ee19e6446b5f55eaefd0e99223e1.jpg)

![](images/06b63a9d371d3f8df0a9d57b0f336fbca6837cfe26da1106a891c99e290b860e.jpg)

![](images/ed92634945ad71da554f8ad8895020042b1505a8d5897766dfd4f13653a02cf2.jpg)  
Figure 15: Visualization of distribution of LossDiff and implicit reward margin for Llama-3.1-8B and Qwen3-8B-Base, respectively.

Table 15: Concrete performance of LossDiff-IRM with noisy validation set, which is corresponding to Figure 4.   

<table><tr><td rowspan="2">Method</td><td colspan="2">UltraFeedback</td><td colspan="2">AlpacaEval</td><td colspan="2">Vicuna-Bench</td></tr><tr><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td><td>Single ↑</td><td>WinRate ↑</td></tr><tr><td colspan="7">Llama-3.1-8B</td></tr><tr><td>Full Data</td><td>5.77</td><td>77.61</td><td>5.87</td><td>78.41</td><td>6.04</td><td>73.75</td></tr><tr><td>LossDiff-IRM</td><td>6.54</td><td>83.97</td><td>6.84</td><td>87.08</td><td>7.06</td><td>86.88</td></tr><tr><td>+ Noise Rate = 0.1</td><td>6.44</td><td>83.79</td><td>6.69</td><td>85.99</td><td>6.76</td><td>81.56</td></tr><tr><td>+ Noise Rate = 0.2</td><td>6.19</td><td>80.76</td><td>6.35</td><td>81.30</td><td>6.67</td><td>78.44</td></tr><tr><td>+ Noise Rate = 0.3</td><td>6.19</td><td>80.71</td><td>6.24</td><td>82.03</td><td>6.54</td><td>82.50</td></tr><tr><td>+ Noise Rate = 0.4</td><td>5.95</td><td>79.02</td><td>6.01</td><td>80.37</td><td>6.54</td><td>78.75</td></tr><tr><td colspan="7">Qwen3-8B-Base</td></tr><tr><td>Full Data</td><td>7.64</td><td>61.41</td><td>7.92</td><td>63.85</td><td>8.21</td><td>62.14</td></tr><tr><td>LossDiff-IRM</td><td>8.05</td><td>67.32</td><td>8.36</td><td>71.52</td><td>8.72</td><td>67.19</td></tr><tr><td>+ Noise Rate = 0.1</td><td>7.70</td><td>63.78</td><td>8.11</td><td>68.75</td><td>8.47</td><td>65.62</td></tr><tr><td>+ Noise Rate = 0.2</td><td>7.99</td><td>66.70</td><td>8.26</td><td>69.57</td><td>8.61</td><td>61.25</td></tr><tr><td>+ Noise Rate = 0.3</td><td>7.97</td><td>65.98</td><td>8.15</td><td>69.16</td><td>8.65</td><td>66.25</td></tr><tr><td>+ Noise Rate = 0.4</td><td>7.84</td><td>63.90</td><td>8.26</td><td>68.35</td><td>8.49</td><td>65.62</td></tr></table>

# E.6 MORE ANALYSIS OF PERCENTILE THRESHOLDS

As a supplement, Figure 14 provides the analysis of percentile thresholds $\xi_{\mathrm{small}}$ , $\xi_{\mathrm{large}}$ , $\tau_{\mathrm{small}}$ , $\tau_{\mathrm{large}}$ for Qwen3-8B-Base. The rough trends are similar as for Llama-3.1-8B: performance first improves and then degrades as the thresholds become stricter. Following this observation, we finally set $\xi_{\mathrm{small}}$ and $\xi_{\mathrm{small}}$ as 10, $\tau_{\mathrm{small}}$ and $\tau_{\mathrm{small}}$ as 10 for all models.

# E.7 VISUALIZATION OF DISTRIBUTION OF LOSSDIFF AND IRM

Figure 15 visualizes the LossDiff and IRM distributions for Llama-3.1-8B and Qwen3-8B-Base, respectively. We observe that both LossDiff and IRM exhibit distributional shapes resembling unimodal, Gaussina-like distributions, where the majority of data lies in the middle region and only a small number of data fall in the extremes. In our data selection strategy, both criteria concentrate data in their middle ranges, taking their intersection would not result in an extremely small subset. The overlap between their medium regions remains sufficiently large and high-quality for alignment.

# E.8 ADDITIONAL SUPPLEMENT

As a supplement to Figure 3 and Figure 12, we report the corresponding numerical results in Table 10. In addition, Figure 4 shows the impact of noisy validation sets on LossDiff-IRM under different noise rates, with the detailed results provided in Table 15.
