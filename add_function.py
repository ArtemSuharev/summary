def double_number():
    user_input = input("Введите число: ")
    number = float(user_input)
    return number * 2

if __name__ == "__main__":
    result = double_number()
    print(f"Результат: {result}")
