from fastapi import FastAPI,Depends,Request,HTTPException
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from routers import arrivalreg,crowdreg

app = FastAPI()

app.include_router(arrivalreg.router)
app.include_router(crowdreg.router)