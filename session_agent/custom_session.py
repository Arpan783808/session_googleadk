import json
import logging
from typing import Optional, List, Dict, Any
from uuid import uuid4
from datetime import datetime
from google.adk.memory import VertexAiMemoryBankService
# SQLAlchemy Imports
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, DateTime, Text, select, update
from sqlalchemy.engine.url import make_url

# Google ADK Imports
from google.adk.sessions import BaseSessionService, Session
from google.adk.events import Event  

class Base(DeclarativeBase):
    pass

# this is our custom session model based on which the data is going to be stored
class SessionModel(Base):
    __tablename__ = "adk_sessions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    app_name: Mapped[str] = mapped_column(String, nullable=False)
    user_id: Mapped[str] = mapped_column(String, nullable=False)
    # We store the entire conversation history as a JSON blob
    events: Mapped[str] = mapped_column(Text, default="[]", nullable=False) 
    session_data: Mapped[str] = mapped_column(Text, default="{}", nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

class PostgresSessionService(BaseSessionService):
    def __init__(self, db_url: str):
        try:
            url_obj = make_url(db_url)
            if "sslmode" in url_obj.query:
                new_query = {k: v for k, v in url_obj.query.items() if k != "sslmode"}
                url_obj = url_obj._replace(query=new_query)
            if url_obj.drivername == "postgresql":
                url_obj = url_obj._replace(drivername="postgresql+asyncpg")
            final_url = url_obj.render_as_string(hide_password=False)
        except Exception as e:
            logging.error(f"⚠️ URL Parsing Failed: {e}. Using raw URL.")
            final_url = db_url.replace("postgresql://", "postgresql+asyncpg://")

        self.engine = create_async_engine(final_url, echo=False)
        self.async_session = async_sessionmaker(self.engine, expire_on_commit=False)
        self._tables_created = False

    async def _ensure_tables(self):
        if self._tables_created:
            return
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self._tables_created = True

    async def append_event(self, session: Session, event: Event):
        await self._ensure_tables()
        
        session.events.append(event)
        
        serialized_events = [
            e.model_dump() if hasattr(e, 'model_dump') else e.__dict__ 
            for e in session.events
        ]
        serialized_state = json.dumps(session.state)
        async with self.async_session() as db_session:
            stmt = (
                update(SessionModel)
                .where(SessionModel.id == session.id)
                .values(events=json.dumps(serialized_events, default=str),session_data=serialized_state)
            )
            await db_session.execute(stmt)
            await db_session.commit()

    async def create_session(self, app_name: str, user_id: str, session_id: str = None) -> Session:
        await self._ensure_tables()
        final_id = session_id or str(uuid4())

        async with self.async_session() as db_session:
            result = await db_session.execute(select(SessionModel).where(SessionModel.id == final_id))
            existing = result.scalar_one_or_none()

            if existing:
                loaded_events = []
                loaded_state={}
                if existing.events:
                    raw_list = json.loads(existing.events)
                    loaded_events = raw_list 
                if existing.session_data:
                    loaded_state=json.loads(existing.session_data)
                
                return Session(
                    id=existing.id, 
                    app_name=existing.app_name, 
                    user_id=existing.user_id,
                    events=loaded_events,
                    state=loaded_state
                )

            new_session = SessionModel(
                id=final_id, 
                app_name=app_name, 
                user_id=user_id, 
                events="[]", 
                session_data="{}"
            )
            db_session.add(new_session)
            await db_session.commit()
            return Session(id=final_id, app_name=app_name, user_id=user_id, events=[])

    async def get_session(self, app_name: str, user_id: str, session_id: str) -> Session:
        return await self.create_session(app_name, user_id, session_id)

    async def list_sessions(self, app_name: str, user_id: Optional[str] = None) -> List[Session]:
        await self._ensure_tables()
        async with self.async_session() as db_session:
            stmt = select(SessionModel).where(SessionModel.app_name == app_name)
            if user_id:
                stmt = stmt.where(SessionModel.user_id == user_id)
            result = await db_session.execute(stmt)
            return [
                Session(id=rec.id, app_name=rec.app_name, user_id=rec.user_id, events=json.loads(rec.events))
                for rec in result.scalars().all()
            ]

    async def delete_session(self, session_id: str):
        async with self.async_session() as db_session:
            await db_session.execute(select(SessionModel).where(SessionModel.id == session_id)).delete()
            await db_session.commit()