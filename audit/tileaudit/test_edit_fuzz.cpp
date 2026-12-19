#include <memory>
#include "src_2afc811c/src/models/deepseek1214/edit_draft.hpp"
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Protocol over stdin/stdout:
// P <prompt tokens...>
// Q <history_extra_len> <history_extra...> | <token> <limit> <cursor_override_or_-2>
// C <used>
// R (reset)
int main() {
    std::string line;
    std::vector<int> prompt;
    std::unique_ptr<ds1214::EditDraft> draft;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        char cmd;
        iss >> cmd;
        if (cmd == 'P') {
            prompt.clear();
            int v;
            while (iss >> v) prompt.push_back(v);
            try {
                draft = std::make_unique<ds1214::EditDraft>(prompt);
                std::cout << "OK " << draft->begin << " " << draft->end << "\n";
            } catch (const std::exception &e) {
                std::cout << "ERR " << e.what() << "\n";
            }
        } else if (cmd == 'Q') {
            int k, token, limit;
            iss >> k;
            std::vector<int> hist = prompt;
            for (int i = 0; i < k; ++i) {
                int v; iss >> v; hist.push_back(v);
            }
            iss >> token >> limit;
            try {
                auto g = draft->propose(hist, token, limit);
                std::cout << "RES " << draft->source << " " << draft->cursor << " " << g.size();
                for (int x : g) std::cout << " " << x;
                std::cout << "\n";
            } catch (const std::exception &e) {
                std::cout << "ERR " << e.what() << "\n";
            }
        } else if (cmd == 'C') {
            int used;
            iss >> used;
            try {
                draft->committed(used);
                std::cout << "CUR " << draft->cursor << "\n";
            } catch (const std::exception &e) {
                std::cout << "ERR " << e.what() << "\n";
            }
        }
    }
    return 0;
}
