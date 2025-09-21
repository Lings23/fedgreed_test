import os
from pathlib import Path

from pydantic import BaseModel, ValidationInfo, field_validator
from yaml import safe_load


class Server(BaseModel):
    strategy: str
    #服务器端聚合策略
    fraction_fit: float
    #服务器端训练集占比
    fraction_eval: float
    #服务器端评估集占比
    dataset_size: float
    #数据集大小
    num_rounds: int
    #总轮数
    batch_size: int
    #批量大小
    beta: float = 0.2  # For Trimmed Mean Strategy only仅供修剪平均策略使用
    
    # FLAIR-specific parameters
    c_max: int = 2  # Number of clients to punish from top and bottom
    mu: float = 0.9  # Reputation decay factor
    punishment_weight: float = -1.0  # Weight for punished clients
    reward_weight: float = 1.0  # Weight for rewarded clients

    @field_validator("fraction_fit", "fraction_eval", "dataset_size", "beta")
    def validate_percentages(cls, value, info):
        """
        验证百分比字段是否在0.0和1.0之间
        Validate individual percentage fields are between 0.0 and 1.0.
        :param value: Field validator验证百分比字段
        :param info: Instance of Server class
        :return: Validated fields are between 0.0 and 1.0 or raises exception.
        """
        if value < 0.0 or value > 1.0:
            raise ValueError(f"Under server configuration: {info.field_name} must be between 0.0 and 1.0. Got {value}")
        return value

    @field_validator("batch_size", "num_rounds", "c_max")
    def validate_positive(cls, value, info):
        """
        Validate individual fields are positive.
        :param value: Field validator
        :param info: Instance of Server class
        :return: Validated fields are positive values or raises exception.
        """
        if value <= 0:
            raise ValueError(f"Under server configuration: {info.field_name} must be positive. Got {value}")
        return value

    @field_validator("mu")
    def validate_mu(cls, value, info):
        """
        Validate mu is between 0 and 1 for FLAIR strategy.
        :param value: Field validator
        :param info: Instance of Server class
        :return: Validated mu value or raises exception.
        """
        if value <= 0.0 or value >= 1.0:
            raise ValueError(f"Under server configuration: {info.field_name} must be between 0.0 and 1.0. Got {value}")
        return value

    @field_validator("strategy")
    def validate_server_strategy(cls, value: str, info: ValidationInfo):
        """
        Validate strategy type is either Custom, Median or Krum.
        :param value: Field validator
        :param info: Instance of Strategy type
        :return: Validated attack type or raises exception.
        """
        strategy_types = [
            "FedGreed",
            "FLAIR",
            "Mean",
            "Median",
            "Trimmed-Mean",
            "Krum",
            "Multi-Krum",
            "Bulyan",
        ]
        if value not in strategy_types:
            raise ValueError(f"Under server configuration: {info.field_name} must be in {strategy_types}. Got {value}")
        return value


class Client(BaseModel):
    num_clients: int
    #客户端数量
    batch_size: int
    #批量大小
    local_epochs: int
    #本地训练轮数

    @field_validator("num_clients", "batch_size", "local_epochs")
    def validate_positive(cls, value, info):
        """
        Validate individual fields are positive.
        :param value: Field validator
        :param info: Instance of Client class
        :return: Validated fields are positive values or raises exception.
        """
        if value <= 0:
            raise ValueError(f"Under client configuration: {info.field_name} must be positive. Got {value}")
        return value


class Model(BaseModel):
    name: str
    learning_rate: float

    @field_validator("learning_rate")
    def validate_positive(cls, value, info):
        """
        Validate individual fields are positive.
        :param value: Field validator
        :param info: Instance of Model class
        :return: Validated fields are positive values or raises exception.
        """
        if value <= 0:
            raise ValueError(f"Under model configuration: {info.field_name} must be positive. Got {value}")
        return value


class Attack(BaseModel):
    activation_round: int = 0
    #激活轮数
    num_malicious_clients: int = 0
    #恶意客户端数量
    type: str = None
    #攻击类型
    poison_rate: float = 0.5
    #中毒率
    mean: float = 0.0
    #均值
    std: float = 1.0
    #标准差

    @field_validator("activation_round", "num_malicious_clients")
    def validate_non_negative(cls, value, info):
        """
        Validate individual fields are non-negative.
        :param value: Field validator
        :param info: Instance of Attack class
        :return: Validated fields are non-negative values or raises exception.
        """
        if value < 0:
            raise ValueError(f"Under attack configuration: {info.field_name} must be non-negative. Got {value}")
        return value

    @field_validator("type")
    def validate_attack_type(cls, value: str, info: ValidationInfo):
        """
        Validate attack type is either Label Flip, Byzantine Attack or no attack at all (None).
        :param value: Field validator
        :param info: Instance of Attack type
        :return: Validated attack type or raises exception.
        """
        attack_types = ["Label Flip", "Gaussian Noise", "Sign Flip"]
        if value not in attack_types + [None]:
            raise ValueError(f"Under attack configuration: {info.field_name} must be in {attack_types}. Got {value}")
        return value


class Defence(BaseModel):
    activation_round: int = 0
    #激活轮数
    num_selected_clients: int = 0
    #选择的客户端数量
    server_dataset_percentage: float = 1.0
    #服务器数据集百分比

    @field_validator("server_dataset_percentage")
    def validate_percentages(cls, value: float, info: ValidationInfo):
        """
        Validate individual percentage fields are between 0.0 and 1.0.
        :param value: Field validator
        :param info: Instance of Defence class
        :return: Validated fields are between 0.0 and 1.0 or raises exception.
        """
        if value < 0.0 or value > 1.0:
            raise ValueError(f"Under attack configuration: {info.field_name} must be between 0.0 and 1.0. Got {value}")
        return value

    @field_validator("activation_round", "num_selected_clients")
    def validate_non_negative(cls, value: int, info: ValidationInfo):
        """
        Validate individual fields are non-negative.
        :param value: Field validator
        :param info: Instance of Defence class
        :return: Validated fields are non-negative values or raises exception.
        """
        if value < 0:
            raise ValueError(f"Under defence configuration: {info.field_name} must be non-negative. Got {value}")
        return value


class General(BaseModel):
    use_wandb: bool
    #是否使用wandb
    random_seed: int
    #随机种子


class Backend(BaseModel):
    client_resources: dict[str, float]
    #客户端资源


class Config(BaseModel):
    server: Server
    client: Client
    model: Model
    attack: Attack
    defence: Defence
    general: General
    backend: Backend
    config_path: Path

    def __init__(self, config_path: Path) -> None:
        if config_path.is_file():
            with open(config_path) as f:
                config = safe_load(f)
                if "attack" not in config:
                    config.update({"attack": Attack()})
                if "defence" not in config:
                    config.update({"defence": Defence()})
                    #如果配置文件中没有attack和defence字段，则使用默认值
            config.update({"config_path": config_path})
            #更新配置文件路径
            super().__init__(**config)
            #初始化配置
        else:
            raise FileNotFoundError("Error: yaml config file not found.")

    @field_validator("attack")
    def validate_malicious_users(cls, value: Attack, info: ValidationInfo):
        """
        Check that the number of malicious users is valid.
        It should not exceed the total number of clients.
        :param value: Instance of Attack class
        :param info: Instance of Config class
        :return: Validated number of malicious users or raise exception
        """
        if "client" not in info.data.keys():
            raise ValueError("Client arguments are not properly defined.")
        num_clients = info.data["client"].num_clients
        if num_clients < value.num_malicious_clients:
            raise ValueError(
                f"Number of malicious clients ({value.num_malicious_clients}) cannot exceed "
                f"total number of clients ({num_clients}). "
            )
        return value

    @field_validator("attack", "defence")
    def validate_activation_round(cls, value: Attack | Defence, info: ValidationInfo):
        """
        Check that the activation round (Attack or Defence attribute) is valid.
        It should not exceed the total number of FL rounds.
        :param value: Instance of Attack or Defence class
        :param info: Instance of Config class
        :return: Validated activation round or raise exception
        """
        if "server" not in info.data.keys():
            raise ValueError("Server arguments are not properly defined.")
        num_rounds = info.data["server"].num_rounds
        activation_round = value.activation_round
        if num_rounds < activation_round:
            raise ValueError(
                f"Activation round for '{info.field_name}' cannot exceed total number of FL rounds ({num_rounds}). "
                f"Got activation round={activation_round}"
            )
        return value


PROJECT_NAME = "FedGreed FL Defense Project"
FOLDER_DIR = Path(__file__).parent.parent
config_file = FOLDER_DIR / f"configs/{os.getenv('config_file_name', 'config')}.yaml"
settings = Config(config_file)
#初始化配置
