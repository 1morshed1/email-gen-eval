from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    google_api_key: str = ""
    google_api_key_2: str = ""
    groq_api_key: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def get_google_keys(self) -> list[str]:
        keys = [k for k in [self.google_api_key, self.google_api_key_2] if k]
        return keys if keys else [""]


settings = Settings()
