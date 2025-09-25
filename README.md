## 使用说明 (Usage Instructions)

为了更加方便的让我们的方法作为您的 baseline，我们将代码当中的 **检索模块**（`retrieval_and_rerank` 函数）和 **大模型问答模块**（`call_model` 函数）进行了简化。您完全可以使用自己的检索模块和问答模块来实现我们的方法，并作为您的基线。

To make it easier for you to use our method as a baseline, we simplified the **retrieval module** (`retrieval_and_rerank` function) and the **large language model QA module** (`call_model` function). You are free to use your own retrieval and QA modules to implement our method and treat it as your baseline.

---

### 复现我们的结果 (Reproducing Our Results)

当然，如果您想要复现我们的结果，您可以参考以下信息：  
1. **检索模块**：您可以参考这篇 ACL 2024 的工作 [SlimPlm](https://github.com/plageon/SlimPlm)，实现 **BM25+E5** 检索。  
2. **问答模块**：我们论文当中使用的是 **gpt-4o-2024-08-06**，同时需要将 `temperature` 参数和 `top_p` 参数设置为 **0.1** 以寻求更加一致的输出。  
   - 关于我们基于 **Llama-3.1-8B-Instruct** 训练的模型，您可以找到 [LoRA 权重](https://huggingface.co/luohaibo/TAIKC/tree/main)，并使用 **LLaMA-Factory** 与原始的 **Llama-3.1-8B-Instruct** 权重进行合并。

If you would like to reproduce our results, please refer to the following information:  
1. **Retrieval module**: You can refer to the ACL 2024 work [SlimPlm](https://github.com/plageon/SlimPlm) to implement **BM25+E5** retrieval.  
2. **QA module**: In our paper, we used **gpt-4o-2024-08-06** with `temperature=0.1` and `top_p=0.1` to achieve more consistent outputs.  
   - For our model trained on **Llama-3.1-8B-Instruct**, you can find the [LoRA weights](https://huggingface.co/luohaibo/TAIKC/tree/main) and merge them with the original **Llama-3.1-8B-Instruct** weights using **LLaMA-Factory**.

---

### 联系方式 (Contact)

最后，非常感谢您能够关注到我们的工作。如果您有任何问题，请联系 **luohaibo@stumail.neu.edu.cn**。我们非常高兴能够因此与您取得联系。  

Finally, thank you very much for your interest in our work. If you have any questions, please contact **luohaibo@stumail.neu.edu.cn**. We would be delighted to hear from you.
