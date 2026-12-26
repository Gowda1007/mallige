import { describe, expect, it } from "vitest";
import { getSeasonalFlower } from "./flowers";

describe("getSeasonalFlower", () => {
  it("maps summer months to mallige", () => {
    expect(getSeasonalFlower(new Date(2026, 3, 15)).flower).toBe("mallige");
  });

  it("maps early monsoon months to sampige", () => {
    expect(getSeasonalFlower(new Date(2026, 5, 10)).flower).toBe("sampige");
  });

  it("maps december to sevantige", () => {
    expect(getSeasonalFlower(new Date(2026, 11, 27)).flower).toBe("sevantige");
  });
});
