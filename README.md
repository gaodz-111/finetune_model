功能介绍
通过Web界面调用模型训练任务，支持参数配置、训练状态监控和结果返回

接口地址
http://...:port

参数说明
modle_name:如果使用'e5','bge','bert'模型直接输入e5,bge,bert ;如果使用其他模型，上传模型，输入模型所在地址。
Upload trainFile:上传训练集数据(json格式)
Upload testFile：上传测试集数据(json格式)
batch_size:训练批次大小
num_epochs:训练轮次
gpu_number:指定gpu
output_dir:保存训练后模型的地址
num_sample:Setfit所需参数(每个标签抽取num_sample个样本)
wandb api_key:wandb密钥

技术框架

Setfit
Gradio


