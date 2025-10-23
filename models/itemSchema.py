from pydantic import BaseModel, Field, field_validator
from typing import List
from datetime import date


class ManufacturerAddress(BaseModel):
    street: str = Field(..., description="Street address")
    city: str = Field(..., description="City name")
    state: str | None = Field(None, description="State or province")
    postal_code: str = Field(..., pattern=r"^\d{4,10}$", description="ZIP or postal code")
    country: str = Field(..., description="Country name")


class Price(BaseModel):
    full_price: float = Field(..., ge=0, description="Regular price")
    sale_price: float = Field(..., ge=0, description="Discounted price")

    @field_validator("sale_price")
    def sale_cannot_exceed_full(cls, v, info):
        full_price = info.data.get("full_price")
        if full_price is not None and v > full_price:
            raise ValueError("Sale price cannot exceed full price")
        return v


class UserReview(BaseModel):
    review_date: date = Field(..., description="Date of the review")
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 to 5")
    comment: str = Field(..., min_length=3, description="User's review comment")


class Item(BaseModel):
    item_id: str = Field(..., description="Unique identifier for the item")
    item_name: str = Field(..., min_length=2, description="Name of the furniture item")
    item_description: str | None = Field(None, description="Detailed description of the item")
    brand: str = Field(..., description="Brand/manufacturer name")
    manufacturer_address: ManufacturerAddress
    prices: Price
    categories: List[str] = Field(..., min_length=1, description="List of category tags")
    user_reviews: List[UserReview] = Field(default_factory=list, description="Array of user reviews")
    notes: str | None = Field(None, description="Additional notes about the item")
class ItemList(BaseModel):
    items: List[Item]