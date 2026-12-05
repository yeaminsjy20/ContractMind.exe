"""Authentication endpoints for optional enterprise workspace sign-in."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, status
from jose import JWTError, jwt
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.security import create_access_token, get_password_hash, verify_password
from app.database import get_db
from app.models.user import User

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthRegisterRequest(BaseModel):
    email: str
    password: str
    full_name: str = "Enterprise Counsel"


class AuthLoginRequest(BaseModel):
    email: str
    password: str


@router.post("/register")
async def register_user(
    payload: AuthRegisterRequest, db: AsyncSession = Depends(get_db)
) -> dict:
    existing = await db.execute(select(User).where(User.email == payload.email))
    if existing.scalars().first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
        )
    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=get_password_hash(payload.password),
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    token = create_access_token(user.id)
    return {"access_token": token, "token_type": "bearer", "user_id": user.id}


@router.post("/token")
async def login_for_token(
    payload: AuthLoginRequest, db: AsyncSession = Depends(get_db)
) -> dict:
    res = await db.execute(select(User).where(User.email == payload.email))
    user = res.scalars().first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    token = create_access_token(user.id)
    return {"access_token": token, "token_type": "bearer", "user_id": user.id}


@router.get("/me")
async def get_workspace_profile(
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Verify Bearer JWT token if provided and return real authentication status."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return {
            "workspace": "ContractMind Legal Studio v3.0",
            "role": "Guest Counsel",
            "authenticated": False,
        }
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        user_id = payload.get("sub")
        if not user_id:
            raise JWTError("Missing subject")
        res = await db.execute(select(User).where(User.id == user_id))
        user = res.scalars().first()
        if not user:
            return {
                "workspace": "ContractMind Legal Studio v3.0",
                "role": "Guest Counsel",
                "authenticated": False,
            }
        return {
            "workspace": "ContractMind Legal Studio v3.0",
            "user_id": user.id,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
            "authenticated": True,
        }
    except JWTError:
        return {
            "workspace": "ContractMind Legal Studio v3.0",
            "role": "Guest Counsel",
            "authenticated": False,
        }
