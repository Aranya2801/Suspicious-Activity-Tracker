from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.db import get_db
from backend.app.models import User
from backend.app.schemas import Token, UserCreate, UserOut
from backend.app.security import check_password, current_user, hash_password, make_token, oauth2

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=201)
async def register(body: UserCreate, request: Request, db: Session = Depends(get_db)):
    """The very first account becomes admin (bootstrap). After that only an
    admin can create accounts."""
    n_users = db.scalar(select(func.count(User.id)))
    role = "admin"
    if n_users:
        token = await oauth2(request)
        admin = current_user(token, db)
        if admin.role != "admin":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "only an admin can create users")
        role = body.role
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(status.HTTP_409_CONFLICT, "username taken")
    user = User(username=body.username, password_hash=hash_password(body.password), role=role)
    db.add(user)
    db.commit()
    return user


@router.post("/token", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == form.username))
    if not user or not check_password(form.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong username or password")
    return Token(access_token=make_token(user))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user
