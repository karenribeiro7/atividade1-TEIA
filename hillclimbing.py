import copy
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def gerar_vizinhos_knapsack(solucao, n_vizinhos=20):
    """
    Gera vizinhos para o problema knapsack
    Estratégia: flip de um bit aleatório
    Args:
        solucao: solução binária atual
        n_vizinhos: número de vizinhos
    Returns:
        list: lista de vizinhos
    """
    vizinhos = []
    n_itens = len(solucao)

    # Gerar vizinhos por flip de bit
    sorted_pos = []
    for i in range(n_vizinhos):
        # Escolher posição aleatória para flip
        pos = random.randint(0, n_itens - 1)
        if pos in sorted_pos:
            continue

        vizinho = solucao.copy()
        vizinho[pos] = 1 - vizinho[pos]  # Flip do bit
        vizinhos.append(vizinho)
        sorted_pos.append(pos)

    return vizinhos

class HillClimbing:
    def __init__(self, funcao_fitness, gerar_vizinhos, maximizar=True):
        """
        Inicializa o algoritmo Hill Climbing
        Args:
            funcao_fitness: função que avalia soluções
            gerar_vizinhos: função que gera vizinhos de uma solução
            maximizar: True para maximização, False para minimização
        """
        self.funcao_fitness = funcao_fitness
        self.gerar_vizinhos = gerar_vizinhos
        self.maximizar = maximizar
        self.historico = []

    def executar(self, solucao_inicial, max_iteracoes=1000, verbose=False):
        """
        Executa o algoritmo Hill Climbing
        Args:
            solucao_inicial: solução inicial
            max_iteracoes: número máximo de iterações
            verbose: imprimir progresso
        Returns:
            tuple: (melhor_solucao, melhor_fitness, historico)
        """
        solucao_atual = copy.deepcopy(solucao_inicial)
        fitness_atual = self.funcao_fitness(solucao_atual)

        self.historico = [fitness_atual]
        iteracao = 0
        melhorias = 0

        if verbose:
            print(f"Iteração {iteracao}: Fitness = {fitness_atual:.4f}")

        while iteracao < max_iteracoes:
            iteracao += 1

            # Gerar vizinhos
            vizinhos = self.gerar_vizinhos(solucao_atual)

            # Avaliar vizinhos e encontrar o melhor
            melhor_vizinho = None
            melhor_fitness_vizinho = fitness_atual

            for vizinho in vizinhos:
                fitness_vizinho = self.funcao_fitness(vizinho)

                # Verificar se é melhor
                eh_melhor = (
                    fitness_vizinho > melhor_fitness_vizinho
                    if self.maximizar
                    else fitness_vizinho < melhor_fitness_vizinho
                )

                if eh_melhor:
                    melhor_vizinho = vizinho
                    melhor_fitness_vizinho = fitness_vizinho

            # Se encontrou vizinho melhor, move para ele
            if melhor_vizinho is not None:
                solucao_atual = copy.deepcopy(melhor_vizinho)
                fitness_atual = melhor_fitness_vizinho
                melhorias += 1

                if verbose:
                    print(f"Iteração {iteracao}: Fitness = {fitness_atual:.4f}")
            else:
                # Nenhum vizinho melhor encontrado - parar
                if verbose:
                    print(f"Convergiu na iteração {iteracao}")
                break

            self.historico.append(fitness_atual)

        if verbose:
            print(f"Melhorias realizadas: {melhorias}")
            print(f"Fitness final: {fitness_atual:.4f}")

        return solucao_atual, fitness_atual, self.historico

def _knapsack_constants(dim):
    GANHOS = []
    PESOS = []
    CAPACIDADE_MAXIMA = 0

    if dim == 20:
        GANHOS = [92, 4, 43, 83, 84, 68, 92, 82, 6, 44, 32, 18, 56, 83, 25, 96, 70, 48, 14, 58]
        PESOS = [44, 46, 90, 72, 91, 40, 75, 35, 8, 54, 78, 40, 77, 15, 61, 17, 75, 29, 75, 63]
        CAPACIDADE_MAXIMA = 878

    return GANHOS, PESOS, CAPACIDADE_MAXIMA


def knapsack(solution, dim=20):
    """
    Avalia uma seleção de itens para o problema da mochila com 10 dimensões.
    https://en.wikipedia.org/wiki/Knapsack_problem
    Args:
        solution: lista binária [0,1,0,1,...] indicando quais itens foram selecionados
    Returns:
        tuple: (valor_total, peso_total, é_válido)
    """

    # A instância implementada considera 10 dimensões
    assert len(solution) == dim, "A solução deve ter exatamente 20 dimensões."

    # Valores dos itens (benefícios)
    GANHOS, PESOS, CAPACIDADE_MAXIMA = _knapsack_constants(dim)

    # Calcula valor total e peso total dos itens selecionados
    ganho_total = 0
    peso_total = 0

    for i in range(len(solution)):
        if solution[i] == 1:  # Item foi selecionado
            ganho_total += GANHOS[i]
            peso_total += PESOS[i]

    # Verifica se a solução é válida (não excede a capacidade)
    eh_valido = peso_total <= CAPACIDADE_MAXIMA

    if not eh_valido:
        ganho_total = 0

    return ganho_total, peso_total, eh_valido


# Exemplos de uso:
def test_knapsack():
    print("=== EXEMPLOS DE USO ===\n")

    # Exemplo 1: Selecionar apenas o item 1 (índice 1)
    selecao1 = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    valor, peso, valido = knapsack(selecao1)
    print(f"Seleção: {selecao1}")
    print(f"Valor: {valor}, Peso: {peso}, Válido: {valido}\n")

    # Exemplo 2: Selecionar itens leves (índices 1, 4, 6)
    selecao2 = [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0]
    valor, peso, valido = knapsack(selecao2)
    print(f"Seleção: {selecao2}")
    print(f"Valor: {valor}, Peso: {peso}, Válido: {valido}\n")

    # Exemplo 3: Tentar selecionar muitos itens (pode exceder capacidade)
    selecao3 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    valor, peso, valido = knapsack(selecao3)
    print(f"Seleção: {selecao3}")
    print(f"Valor: {valor}, Peso: {peso}, Válido: {valido}\n")

    # Mostra informações dos itens
    print("=== INFORMAÇÕES DOS ITENS ===")
    ganhos = [92, 4, 43, 83, 84, 68, 92, 82, 6, 44, 32, 18, 56, 83, 25, 96, 70, 48, 14, 58]
    pesos = [44, 46, 90, 72, 91, 40, 75, 35, 8, 54, 78, 40, 77, 15, 61, 17, 75, 29, 75, 63]

    print("Item | Valor | Peso | Razão Valor/Peso")
    print("-" * 30)
    for i in range(20):
        razao = ganhos[i] / pesos[i]
        print(f"{i:4d} | {ganhos[i]:5d} | {pesos[i]:4d} | {razao:.3f}")

    print("\nCapacidade máxima da mochila: 878")


# Executar exemplos
if __name__ == "__main__":
   # test_knapsack()

    # RESPOSTA: A SOLUÇÃO ÓTIMA
    # Valor máximo ótimo: 295
    # Seleção ótima: [0, 1, 1, 1, 0, 0, 0, 1, 1, 1]

    # optimal_value, optimal_weight, is_valid = knapsack(
    #     [0, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    # )  # Exemplo de uso da função

    # print(
    #     f"Valor ótimo: {optimal_value}, Peso ótimo: {optimal_weight}, Válido: {is_valid}"
    # )
    
        # Configuração do problema knapsack
    DIM = 20
    MAX_ITERACOES = 200

    # Gerar solução inicial aleatória
    solucao_inicial = [int(random.random() > 0.8) for _ in range(DIM)]

    # Inicializar e executar Hill Climbing
    hill_climbing = HillClimbing(    
        funcao_fitness=lambda sol: knapsack(sol, dim=DIM)[0],  # Maximizar valor total
        gerar_vizinhos=gerar_vizinhos_knapsack,
        maximizar=True,
    )

    melhores_solucoes = []

    for fitness in range(0,30):
        melhor_solucao, melhor_fitness, historico = hill_climbing.executar(
        solucao_inicial, max_iteracoes=MAX_ITERACOES, verbose=True
        )

        melhores_solucoes.append(melhor_fitness)

        print(f"\n=== RESULTADOS FINAIS ITERAÇÃO PARA O FITNESS {fitness}  ===")
        print(f"Solução inicial: {solucao_inicial}")
        print(f"Melhor solução: {melhor_solucao}")
        print(f"Melhor valor total: {melhor_fitness}")
        peso_total = knapsack(melhor_solucao, dim=DIM)[1]
        print(f"Peso total da melhor solução: {peso_total}")

        print("\nHistórico de fitness ao longo das iterações :")
        print(historico)

    print("\n== MELHORES SOLUÇÕES ==")
    print(melhores_solucoes)
    df = pd.DataFrame(melhores_solucoes)
    data_array = df.to_numpy()
    np.savetxt('resultados_finais.txt', data_array, fmt='%.0f')
    
    print("\n== MÉDIA ==")
    print(np.mean(melhores_solucoes))

    print("\n== DESVIO-PADRÃO ==")
    print(np.std(melhores_solucoes))

    print("\n== BOX-PLOT ==")
    
    sns.set_theme(style="ticks", palette="pastel")
    sns.set_style("ticks")
    results = np.loadtxt("resultados_finais.txt")
    resultados = results.tolist()
    algoritmo  = ['Hill Climbing'] * len(resultados)

    df_result = pd.DataFrame({'fitness': resultados, 'algoritmo' : algoritmo})
    sns.boxplot(df_result, x="algoritmo", y = 'fitness')
    plt.savefig('Boxplots1.png')
   

    

