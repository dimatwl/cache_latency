CXX := g++
CXXFLAGS := -O3 -std=gnu++20 -pthread -Wall -Wextra -Wpedantic
LDFLAGS := -pthread

TARGET := latency_matrix
SRC := src/main.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC) $(LDFLAGS)

.PHONY: clean
clean:
	rm -f $(TARGET)


