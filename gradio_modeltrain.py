import gradio as gr
from datasets import load_dataset, Dataset
from setfit import SetFitModel, Trainer, TrainingArguments, sample_dataset, SetFitTrainer
import json
import os
import wandb
import torch
from torch import cuda
from dotenv import load_dotenv  # 新增：用于加载.env文件

# ===================== 加载.env文件配置 =====================
# 优先加载当前目录的.env文件，不存在则不报错（使用默认值）
env_path = ".env"
if os.path.exists(env_path):
    load_dotenv(env_path, override=True)  # override=True：用.env文件覆盖系统环境变量
    print(f"成功加载.env文件：{env_path}")
else:
    print(f"未找到.env文件，将使用系统环境变量或默认值")

# ===================== 配置常量定义 =====================
# 配置键名映射（统一管理，便于维护）
CONFIG_KEYS = {
    # 模型路径配置（.env中必填项，使用对应模型时需配置）
    "MODEL_E5_PATH": "MODEL_E5_PATH",
    "MODEL_BGE_PATH": "MODEL_BGE_PATH",
    "MODEL_BERT_PATH": "MODEL_BERT_PATH",
    # HF镜像配置
    "HF_ENDPOINT": "HF_ENDPOINT",
    # Gradio服务配置
    "GRADIO_SERVER_NAME": "GRADIO_SERVER_NAME",
    "GRADIO_SERVER_PORT": "GRADIO_SERVER_PORT",
    "GRADIO_SHARE": "GRADIO_SHARE",
    # 训练默认参数配置（.env中可选项，用于界面默认值）
    "DEFAULT_BATCH_SIZE": "DEFAULT_BATCH_SIZE",
    "DEFAULT_NUM_EPOCHS": "DEFAULT_NUM_EPOCHS",
    "DEFAULT_NUM_SAMPLE": "DEFAULT_NUM_SAMPLE",
    "DEFAULT_GPU_NUMBER": "DEFAULT_GPU_NUMBER",
    "DEFAULT_OUTPUT_DIR": "DEFAULT_OUTPUT_DIR",
    # Wandb配置（.env中可选项）
    "WANDB_API_KEY": "WANDB_API_KEY",
    # 训练超参数配置（.env中可选项）
    "BODY_LEARNING_RATE": "BODY_LEARNING_RATE",
    "HEAD_LEARNING_RATE": "HEAD_LEARNING_RATE",
    "L2_WEIGHT": "L2_WEIGHT"
}


# ===================== 配置读取工具函数 =====================
def get_config(key, default=None, type_convert=None):
    """
    从.env文件/系统环境变量读取配置
    :param key: 配置键名（来自CONFIG_KEYS）
    :param default: 最终默认值（当.env和系统环境变量都未配置时使用）
    :param type_convert: 类型转换函数（如int, float, bool）
    :return: 转换后的配置值
    """
    config_key = CONFIG_KEYS[key]
    # 从环境变量读取（.env文件已被load_dotenv加载到环境变量中）
    value = os.environ.get(config_key, default)

    if value is None or type_convert is None:
        return value

    # 布尔值特殊处理（支持.env中填写 true/false/1/0/yes/no）
    if type_convert == bool:
        return str(value).strip().lower() in ("true", "1", "yes", "y")

    # 其他类型转换（处理可能的类型错误）
    try:
        return type_convert(value.strip()) if isinstance(value, str) else type_convert(value)
    except (ValueError, TypeError) as e:
        print(f"警告：配置项 {config_key} 的值 '{value}' 无法转换为 {type_convert.__name__}，使用默认值 {default}")
        return default


# ===================== 基础配置初始化 =====================
# 配置HF镜像（优先.env，默认使用hf-mirror）
hf_endpoint = get_config("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_ENDPOINT"] = hf_endpoint  # 全局生效

# 训练超参数（.env可配置，默认值兜底）
DEFAULT_BODY_LR = get_config("BODY_LEARNING_RATE", 1e-5, float)
DEFAULT_HEAD_LR = get_config("HEAD_LEARNING_RATE", 1e-3, float)
DEFAULT_L2_WEIGHT = get_config("L2_WEIGHT", 1e-2, float)


# ===================== 工具函数 =====================
def check_gpu_memory(gpu_number, batch_size, required_memory_threshold=0.95):
    try:
        gpu_num = int(gpu_number.split(",")[0]) if gpu_number else 0  # 只检查第一个GPU
        device = torch.device(f"cuda:{gpu_num}")
        if not cuda.is_available():
            print("CUDA不可用，跳过显存检查")
            return False

        total_memory = cuda.get_device_properties(device).total_memory
        allocated_memory = cuda.max_memory_allocated(device)
        memory_usage_ratio = allocated_memory / total_memory

        if memory_usage_ratio >= required_memory_threshold:
            print(
                f"GPU {gpu_num} 显存使用率 {memory_usage_ratio * 100:.2f}%，超过阈值 {required_memory_threshold * 100}%")
            return False

        print(f"GPU {gpu_num} 显存使用率 {memory_usage_ratio * 100:.2f}%，正常运行")
        return True
    except Exception as e:
        print(f"GPU显存检查失败：{e}")
        return False


def get_labels(file_path):
    """从训练集文件中提取去重后的标签"""
    label_set = set()
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if 'label' in item:
                        label_set.add(item['label'])
                except json.JSONDecodeError as e:
                    print(f"警告：文件第{line_num}行JSON格式无效，跳过 - {e}")
        return list(label_set)
    except FileNotFoundError:
        raise FileNotFoundError(f"标签文件不存在：{file_path}")
    except Exception as e:
        raise RuntimeError(f"读取标签失败：{e}")


def get_model(model_name, label_file_path):
    """根据模型名称从.env配置的路径加载模型"""
    try:
        # 验证输入
        if not label_file_path:
            raise ValueError("训练集文件不能为空（用于提取标签）")
        if not model_name:
            raise ValueError("模型名称不能为空")

        # 提取标签
        labels = get_labels(label_file_path)
        if not labels:
            raise ValueError("从训练集文件中未提取到任何有效标签")
        print(f"提取到标签：{labels}")

        # 根据模型名称获取.env配置的路径
        if model_name == 'e5':
            model_path = get_config("MODEL_E5_PATH")
            if not model_path:
                raise EnvironmentError("请在.env文件中配置 MODEL_E5_PATH（e5模型路径/HF ID）")
        elif model_name == 'bge':
            model_path = get_config("MODEL_BGE_PATH")
            if not model_path:
                raise EnvironmentError("请在.env文件中配置 MODEL_BGE_PATH（bge模型路径/HF ID）")
        elif model_name == 'bert':
            model_path = get_config("MODEL_BERT_PATH")
            if not model_path:
                raise EnvironmentError("请在.env文件中配置 MODEL_BERT_PATH（bert模型路径/HF ID）")
        else:
            model_path = model_name  # 自定义模型路径/HF ID（直接使用输入值）
            print(f"使用自定义模型路径/HF ID：{model_path}")

        # 加载模型
        print(f"开始加载模型：{model_path}")
        model = SetFitModel.from_pretrained(model_path, labels=labels)
        print("模型加载成功")
        return model
    except Exception as e:
        print(f"模型加载失败：{e}")
        raise  # 抛出异常让上层处理


# ===================== 主训练函数 =====================
def upload_main(
        model_name,
        file_train,
        file_test,
        batch_size,
        num_epochs,
        gpu_number,
        output_dir,
        num_sam,
        api_key
):
    try:
        # 1. 配置参数合并（界面输入 > .env配置 > 默认值）
        # Wandb API Key
        wandb_api_key = api_key or get_config("WANDB_API_KEY")
        if wandb_api_key:
            wandb.login(key=wandb_api_key)
            print("Wandb登录成功")
        else:
            print("未在.env或界面中配置Wandb API Key，使用匿名模式")
            wandb.login(anonymous="allow")

        # GPU配置
        gpu_number = gpu_number or get_config("DEFAULT_GPU_NUMBER", "0")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_number
        print(f"使用GPU编号：{gpu_number}")

        # 训练参数（处理类型转换和默认值）
        batch_size = int(batch_size) if batch_size is not None else get_config("DEFAULT_BATCH_SIZE", 8, int)
        num_epochs = int(num_epochs) if num_epochs is not None else get_config("DEFAULT_NUM_EPOCHS", 3, int)
        num_sam = int(num_sam) if num_sam is not None else get_config("DEFAULT_NUM_SAMPLE", 1000, int)
        output_dir = output_dir or get_config("DEFAULT_OUTPUT_DIR", "./trained_setfit_model")

        # 2. 输入合法性校验
        if not file_train or not file_test:
            return "错误：训练集和测试集文件必须上传（JSON格式）"
        if not model_name:
            return "错误：模型名称不能为空（支持e5/bge/bert/自定义HF ID）"

        # 3. 模型加载
        try:
            model = get_model(model_name, file_train)
        except Exception as e:
            return f"模型加载失败：{str(e)}"

        # 4. GPU显存检查（可选启用）
        # if not check_gpu_memory(gpu_number, batch_size):
        #     return "错误：GPU显存不足，请减小batch_size或更换显存更大的GPU"

        # 5. 设备部署
        device = "cuda" if cuda.is_available() else "cpu"
        model = model.to(device)
        print(f"模型部署到设备：{device}")

        # 6. 数据集加载
        print("开始加载数据集...")
        try:
            # 训练集（采样）
            train_dataset = load_dataset('json', data_files=file_train)['train']
            original_train_size = len(train_dataset)
            train_dataset = sample_dataset(train_dataset, num_samples=num_sam)
            print(f"训练集：原始规模{original_train_size} → 采样后规模{len(train_dataset)}")

            # 测试集
            eval_dataset = load_dataset('json', data_files=file_test)['train']
            print(f"测试集规模：{len(eval_dataset)}")
        except Exception as e:
            return f"数据集加载失败：{str(e)}（请确保JSON文件格式正确，每行一条数据）"

        # 7. 训练参数配置
        training_args = TrainingArguments(
            batch_size=batch_size,
            num_epochs=num_epochs,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            sampling_strategy="undersampling",
            body_learning_rate=DEFAULT_BODY_LR,
            head_learning_rate=DEFAULT_HEAD_LR,
            l2_weight=DEFAULT_L2_WEIGHT,
            output_dir=os.path.join(output_dir, "checkpoints"),  # 训练 checkpoint 保存目录
            logging_dir=os.path.join(output_dir, "logs"),  # 训练日志保存目录
            logging_strategy="epoch",
            report_to="wandb" if wandb_api_key else "none"  # 有Wandb密钥才上报
        )

        # 8. 训练器初始化
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            metric="accuracy",
            column_mapping={"sentence": "text", "label": "label"}  # 数据集字段映射
        )

        # 9. 模型训练
        print("开始训练...")
        trainer.train()

        # 10. 模型评估
        print("开始评估模型...")
        metrics = trainer.evaluate()
        print(f"评估结果：{metrics}")

        # 11. 模型保存
        print(f"保存模型到：{output_dir}")
        os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在
        model.save_pretrained(output_dir)
        print("模型保存完成！")

        # 格式化输出结果
        return f"训练成功！\n\n评估指标：\n{json.dumps(metrics, ensure_ascii=False, indent=2)}"

    except Exception as e:
        error_msg = f"训练失败：{str(e)}"
        print(error_msg)
        return error_msg


# ===================== Gradio界面配置 =====================
# 从.env读取Gradio服务配置
gradio_server_name = get_config("GRADIO_SERVER_NAME", "172.70.10.42")
gradio_server_port = get_config("GRADIO_SERVER_PORT", 7861, int)
gradio_share = get_config("GRADIO_SHARE", False, bool)

# 界面默认值（从.env读取，无则用默认值）
default_batch_size = get_config("DEFAULT_BATCH_SIZE", 8, int)
default_num_epochs = get_config("DEFAULT_NUM_EPOCHS", 3, int)
default_num_sample = get_config("DEFAULT_NUM_SAMPLE", 1000, int)
default_gpu_number = get_config("DEFAULT_GPU_NUMBER", "0")
default_output_dir = get_config("DEFAULT_OUTPUT_DIR", "./trained_setfit_model")

# 构建Gradio界面
demo = gr.Interface(
    fn=upload_main,
    inputs=[
        gr.Textbox(
            label="模型名称",
            placeholder="支持：e5/bge/bert/自定义HF模型ID",
            value="e5",  # 默认使用e5模型
            info="使用e5/bge/bert时需在.env中配置对应模型路径"
        ),
        gr.File(
            label="上传训练集",
            file_types=[".json"],
            file_count="single",
            info="JSON格式，每行一条数据，包含'sentence'（文本）和'label'（标签）字段"
        ),
        gr.File(
            label="上传测试集",
            file_types=[".json"],
            file_count="single",
            info="格式要求同训练集"
        ),
        gr.Number(
            label="批次大小（batch_size）",
            value=default_batch_size,
            minimum=1,
            maximum=64,
            info=f"默认值：{default_batch_size}（可在.env中通过DEFAULT_BATCH_SIZE配置）"
        ),
        gr.Number(
            label="训练轮数（num_epochs）",
            value=default_num_epochs,
            minimum=1,
            maximum=50,
            info=f"默认值：{default_num_epochs}（可在.env中通过DEFAULT_NUM_EPOCHS配置）"
        ),
        gr.Textbox(
            label="GPU编号",
            value=default_gpu_number,
            info=f"默认值：{default_gpu_number}（可在.env中通过DEFAULT_GPU_NUMBER配置，多GPU用逗号分隔如0,1）"
        ),
        gr.Textbox(
            label="模型输出目录",
            value=default_output_dir,
            info=f"默认值：{default_output_dir}（可在.env中通过DEFAULT_OUTPUT_DIR配置）"
        ),
        gr.Number(
            label="训练集采样数",
            value=default_num_sample,
            minimum=100,
            info=f"默认值：{default_num_sample}（可在.env中通过DEFAULT_NUM_SAMPLE配置）"
        ),
        gr.Textbox(
            label="Wandb API Key",
            placeholder="可选，已在.env中配置则无需填写",
            info="用于实验监控，未配置则使用匿名模式"
        )
    ],
    outputs=gr.Textbox(
        label="训练结果",
        lines=10,
        max_lines=20
    ),
    title="SetFit模型训练平台",
    description="基于.env配置文件的SetFit模型微调工具，支持e5/bge/bert等模型",
    theme=gr.themes.Soft()
)

# ===================== 启动服务 =====================
if __name__ == "__main__":
    # 打印启动信息
    print("=" * 60)
    print("SetFit训练服务启动信息")
    print(f"HF镜像地址：{hf_endpoint}")
    print(f"Gradio服务地址：http://{gradio_server_name}:{gradio_server_port}")
    print(f"公开访问：{'开启' if gradio_share else '关闭'}")
    print(f"默认GPU：{default_gpu_number}")
    print(f"默认输出目录：{default_output_dir}")
    print("=" * 60)

    # 启动Gradio服务
    demo.launch(
        server_name=gradio_server_name,
        server_port=gradio_server_port,
        share=gradio_share,
        show_error=True,  # 界面显示错误详情
        server_error_message="服务启动失败，请检查配置或日志"
    )