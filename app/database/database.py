from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

SQLALCHEMY_DATABASE_URL = "sqlite:///db.sqlite3"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30}
)

Session = sessionmaker(
    bind=engine, autocommit=False, autoflush=False
)

Base = declarative_base() 

def get_db():
    db = Session()
    try:
        yield db
    finally:
        db.close()