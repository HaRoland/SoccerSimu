CXX ?= c++
PYTHON ?= python3
CXXFLAGS ?= -O2 -Wall -Wextra -pedantic
BUILD := build
EXTENSION = $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

.PHONY: core bindings test clean
core: $(BUILD)/test_game

$(BUILD):
	mkdir -p $@

$(BUILD)/test_game: src/game.cpp tests/test_game.cpp include/game.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -Iinclude src/game.cpp tests/test_game.cpp -o $@

bindings: $(BUILD)/space_core$(EXTENSION)

$(BUILD)/space_core$(EXTENSION): src/game.cpp src/bindings.cpp include/game.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -shared -fPIC -Iinclude $$($(PYTHON) -m pybind11 --includes) src/game.cpp src/bindings.cpp -o $@

test: core bindings
	./$(BUILD)/test_game
	PYTHONPATH="$(BUILD):$$PYTHONPATH" $(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v

clean:
	rm -rf $(BUILD)
