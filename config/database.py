from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, TypeVar

from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from app.config.environment import ENV

T = TypeVar("T")


@dataclass
class DatabaseConfig:
    url: str
    pool_size: int = 5
    max_overflow: int = 10
    echo: bool = False


class DatabaseConnector:
    def __init__(self, config: DatabaseConfig):
        self._config = config
        # self._engine: AsyncEngine = create_async_engine(
        #     config.url,
        #     pool_size=config.pool_size,
        #     max_overflow=config.max_overflow,
        #     echo=config.echo,
        # )
        # self._session_factory = sessionmaker(
        #     self._engine, class_=AsyncSession, expire_on_commit=False
        # )
        self._engine: AsyncEngine | None = None
        self._session_factory: sessionmaker[AsyncSession] | None = None

    def init_db(self) -> None:
        if self._engine is None:
            self._engine = create_async_engine(
                self._config.url,
                poolclass=NullPool,
                connect_args={
                    "statement_cache_size": 0,
                    "prepared_statement_cache_size": 0,
                },
                # pool_size=self._config.pool_size,
                # max_overflow=self._config.max_overflow,
                echo=self._config.echo,
            )
        if self._session_factory is None:
            self._session_factory = sessionmaker(self._engine, class_=AsyncSession, expire_on_commit=False)

    # 1. Viết decorator bọc logic vòng đời Session
    def open_session(self, func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            if self._session_factory is None:
                raise RuntimeError("Database chưa được khởi tạo! Cần gọi DB.init_db() trước.")

            if "session" in kwargs and kwargs["session"] is not None:
                return await func(*args, **kwargs)

            # Mở session context
            async with self._session_factory() as session:
                try:
                    # Ép thêm kwarg 'session' vào hàm được bọc
                    kwargs["session"] = session
                    result = await func(*args, **kwargs)
                    await session.commit()
                    return result
                except Exception:
                    await session.rollback()
                    raise

        return wrapper

    @property
    def engine(self) -> AsyncEngine:
        if self._engine is None:
            raise RuntimeError("Database chưa được khởi tạo! Cần gọi DB.init_db() trước.")
        return self._engine

    async def get_session(self) -> AsyncGenerator[AsyncSession]:
        if self._session_factory is None:
            raise RuntimeError("Database chưa được khởi tạo! Cần gọi DB.init_db() trước.")

        async with self._session_factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()


@dataclass
class RedisConfig:
    host: str
    port: int
    password: str | None = None
    db: int = 0


class RedisConnector:
    def __init__(self, config: RedisConfig):
        self._config = config
        self._redis: AsyncRedis | None = None

    def init_db(self) -> None:
        if self._redis is None:
            self._redis = AsyncRedis(
                host=self._config.host,
                port=self._config.port,
                password=self._config.password,
                db=self._config.db,
                decode_responses=True,
            )

    # Decorator bọc logic truyền redis client vào kwargs
    def open_session(self, func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            if self._redis is None:
                raise RuntimeError("Redis chưa được khởi tạo! Cần gọi Redis.init_db() trước.")

            if "redis" in kwargs and kwargs["redis"] is not None:
                return await func(*args, **kwargs)

            try:
                kwargs["redis"] = self._redis
                result = await func(*args, **kwargs)
                return result
            except Exception:
                raise

        return wrapper

    @property
    def client(self) -> AsyncRedis:
        if self._redis is None:
            raise RuntimeError("Redis chưa được khởi tạo! Cần gọi Redis.init_db() trước.")
        return self._redis

    async def get_session(self) -> AsyncGenerator[AsyncRedis]:
        if self._redis is None:
            raise RuntimeError("Redis chưa được khởi tạo! Cần gọi Redis.init_db() trước.")

        try:
            yield self._redis
        except Exception:
            raise

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.close()


POSTGRES_DB = DatabaseConnector(config=DatabaseConfig(url=ENV.postgres_url))
REDIS_DB = RedisConnector(config=RedisConfig(host=ENV.redis_host, port=ENV.redis_port))
