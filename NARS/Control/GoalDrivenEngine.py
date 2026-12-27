# -*- coding: utf-8 -*-
import math
from pynars import Global
from pynars.NARS.DataStructures._py.Concept import Concept
from pynars.NARS.DataStructures._py.Link import TaskLink, TermLink
from pynars.NARS.InferenceEngine.GeneralEngine.GeneralEngine import GeneralEngine
from pynars.NARS.InferenceEngine.KanrenEngine.KanrenEngine import KanrenEngine
from pynars.Narsese import Budget, Task, Goal, Truth, Judgement, Compound, Copula, Connector
from pynars.NAL.Functions.StampFunctions import Stamp_merge
from pynars.NAL.Functions.Tools import project_truth

_ = GeneralEngine()


class GoalContext:
    __slots__ = ('goal', 'used_concepts', 'chain', 'parent_map',
                 'is_success', 'current_node', 'step_counter', 'context_id')
    def __init__(self, goal, context_id):
        self.goal = goal
        self.context_id = context_id
        self.used_concepts = set()
        self.chain = []
        self.parent_map = {}
        self.is_success = False
        self.current_node = None
        self.step_counter = 0


class GoalDrivenEngine:
    _VERBOSE = False
    def __init__(self, memory, global_goals, reasoner, max_steps=10):
        self.memory = memory
        self.global_goals = global_goals
        self.reasoner = reasoner
        self.max_steps = max_steps
    
        self.contexts = {}
        self.context_counter = 0
        self.step_count = 0
        self.last_inference_detail = {}
    
        # UCB 参数：原值全部保留
        self.C_exploration = 1.4
        self.epsilon_tie = 0.1
        self.ACHIEVE_THRESHOLD = 0.01
        self.MAX_ROLLOUT_DEPTH = 300
        self.MAX_FORWARD_PER_STEP = 3
        self.FORWARD_TRUTH_MIN = 0.1
        self.FORWARD_COMPLEXITY_MAX = 200
    
        # 父子传播
        self.goal_parent = {}
        self.goal_achieving = {}
    
        # 推理引擎
        self.inference = GeneralEngine()
        self.kanren_engine = KanrenEngine()
    
        # 原目标与路径记录
        self.last_goal_term = None
        self.last_path_info = None
    
        # 跨 step 持久化的 UCB 统计
        self.edge_stats = {}
        self.parent_stats = {}
        self.inference_event_counter = 0
        self.setup_settled = False
    
        # 每个目标独立保存已经清算的最佳链快照
        self.settled_best_by_goal = {}
    
        # 当前目标的跨 step 推理记录
        self.current_goal_term = None
        self.inference_records = []
    
        # 当前目标下的最佳主链
        self.best_chain = []
        self.best_chain_links = []
        self.best_achieving_level = 0.0
        self.best_chain_length = 0
        self.current_achieving_level = None
        self.achieving_improvement_records = []
    
        # 每个目标最多 300 次成功推理
        self.setup_success_count = 0
    
        # 连续两个 k 批次没有提升时停止
        self.batch_size = None
        self.batch_progress = 0
        self.no_improvement_batches = 0
        self.success_since_improvement = 0
    
        # 停止状态
        self.search_finished = False
        self.stop_reason = None
        self.memory = memory
        self.global_goals = global_goals
        self.reasoner = reasoner
        self.max_steps = max_steps
    
        self.contexts = {}
        self.context_counter = 0
        self.step_count = 0
        self.last_inference_detail = {}
    
        # UCB 参数：原值全部保留
        self.C_exploration = 1.4
        self.epsilon_tie = 0.1
        self.ACHIEVE_THRESHOLD = 0.01
        self.MAX_ROLLOUT_DEPTH = 300
        self.MAX_FORWARD_PER_STEP = 3
        self.FORWARD_TRUTH_MIN = 0.1
        self.FORWARD_COMPLEXITY_MAX = 200
    
        # 父子传播
        self.goal_parent = {}
        self.goal_achieving = {}
    
        # 推理引擎
        self.inference = GeneralEngine()
        self.kanren_engine = KanrenEngine()
    
        # 原目标与路径记录
        self.last_goal_term = None
        self.last_path_info = None
    
        # ------------------------------------------------------------
        # 新增：跨 step 持久化的 UCB 统计
        # n：成功推理次数
        # q：该边获得的最高 achieving level
        # ------------------------------------------------------------
        self.edge_stats = {}
        # 父节点 N：只统计成功 inference event，跨 step 持久化。
        self.parent_stats = {}
        self.inference_event_counter = 0
        self.setup_settled = False
    
        # ------------------------------------------------------------
        # 新增：当前目标的跨 step 推理记录
        # 每条记录保存一次推理结果及其两个前提的来源
        # ------------------------------------------------------------
        self.current_goal_term = None
        self.inference_records = []
    
        # 当前目标下的最佳主链
        self.best_chain = []
        self.best_chain_links = []
        self.best_achieving_level = 0.0
        self.best_chain_length = 0
        self.current_achieving_level = None
        self.achieving_improvement_records = []
    
        # ------------------------------------------------------------
        # 新增：每个目标最多 300 次成功推理
        # 这个计数跨 step 保存
        # ------------------------------------------------------------
        self.setup_success_count = 0
    
        # ------------------------------------------------------------
        # 新增：连续两个 k 批次没有提升时停止
        # batch_size：k
        # batch_progress：当前无提升批次已经走过多少次成功推理
        #  no_improvement_batches：已经完成的无提升批次数
        # success_since_improvement：自上次提升以来成功推理次数
        # ------------------------------------------------------------
        self.batch_size = None
        self.batch_progress = 0
        self.no_improvement_batches = 0
        self.success_since_improvement = 0
    
        # 停止状态
        self.search_finished = False
        self.stop_reason = None
        
    def reset(self):
        # 原有清理逻辑保留
        self.contexts.clear()
        self.context_counter = 0
        self.step_count = 0
        self.last_inference_detail = {}
        self.goal_parent.clear()
        self.goal_achieving.clear()
        self.last_goal_term = None
    
        # 新增状态清理
        self.last_path_info = None
        self.edge_stats.clear()
        self.parent_stats.clear()
        self.inference_event_counter = 0
        self.setup_settled = False
    
        # 清空所有目标的清算快照
        self.settled_best_by_goal.clear()
    
        self.current_goal_term = None
        self.inference_records.clear()
    
        self.best_chain.clear()
        self.best_chain_links.clear()
        self.best_achieving_level = 0.0
        self.best_chain_length = 0
        self.current_achieving_level = None
        self.achieving_improvement_records.clear()
    
        self.setup_success_count = 0
    
        self.batch_size = None
        self.batch_progress = 0
        self.no_improvement_batches = 0
        self.success_since_improvement = 0
    
        self.search_finished = False
        self.stop_reason = None

    # ================================================================
    # OpenNARS TemporalRules.matchingOrder() 的 PyNARS 适配
    # ================================================================
    def _get_temporal_order(self, task):
        """
        获取前提的 temporal order。

        ORDER_NONE       =  2
        ORDER_FORWARD    =  1
        ORDER_CONCURRENT =  0
        ORDER_BACKWARD   = -1

        当前 PyNARS 通过 Statement.copula 的属性表达时序关系，
        不使用 Stamp.t_occurrence。
        """
        term = task.term

        if not term.is_statement:
            return 2  # ORDER_NONE

        if getattr(term, 'is_predictive', False):
            return 1  # ORDER_FORWARD

        if getattr(term, 'is_concurrent', False):
            return 0  # ORDER_CONCURRENT

        if getattr(term, 'is_retrospective', False):
            return -1  # ORDER_BACKWARD

        return 2  # ORDER_NONE：普通非时序关系


    def _temporal_order_compatible(self, premise1, premise2):
        """
        对应 OpenNARS TemporalRules.matchingOrder(order1, order2)：

        两个 order 相同，或者任意一个为 ORDER_NONE，则兼容；
        两个明确的时序 order 不同，则不兼容。
        """
        ORDER_NONE = 2

        order1 = self._get_temporal_order(premise1)
        order2 = self._get_temporal_order(premise2)

        return (
            order1 == order2
            or order1 == ORDER_NONE
            or order2 == ORDER_NONE
        )


    def _reset_goal_runtime_state(self):
        """初始化一个没有历史快照的新目标。
    
        只重置当前目标的搜索统计和 setup 运行状态；
        不删除 Memory 中的知识、拓扑、真值；
        不清空其他目标的清算快照；
        不清空全局父子传播关系。
        """
    
        # ------------------------------------------------------------
        # 1. 当前目标的边统计和父节点统计
        # ------------------------------------------------------------
        self.edge_stats = {}
        self.parent_stats = {}
    
        # 新目标从自己的 event ID 序列开始。
        self.inference_event_counter = 0
    
        # ------------------------------------------------------------
        # 2. 当前目标的推理记录
        # ------------------------------------------------------------
        self.inference_records = []
    
        # ------------------------------------------------------------
        # 3. 当前目标的最佳主链
        # ------------------------------------------------------------
        self.best_chain = []
        self.best_chain_links = []
    
        self.best_achieving_level = 0.0
        self.best_chain_length = 0
    
        # 当前实际 G 与历史最高 G 分开维护。
        self.current_achieving_level = None
    
        # 当前目标的 G 增长记录。
        self.achieving_improvement_records = []
    
        # ------------------------------------------------------------
        # 4. setup 状态
        # ------------------------------------------------------------
        self.setup_settled = False
    
        # 新目标拥有独立的 300 次成功推理预算。
        self.setup_success_count = 0
    
        # ------------------------------------------------------------
        # 5. 连续无提升批次状态
        # ------------------------------------------------------------
        self.batch_size = None
        self.batch_progress = 0
        self.no_improvement_batches = 0
        self.success_since_improvement = 0
    
        # ------------------------------------------------------------
        # 6. 停止状态
        # ------------------------------------------------------------
        self.search_finished = False
        self.stop_reason = None
    
        # ------------------------------------------------------------
        # 7. 清除 Memory 对象的原生访问次数
        #
        # 新目标没有历史快照，因此不能继承其他目标的 N。
        # 这里只清零 visit_count，不删除 Concept、Link、
        # belief、知识或拓扑结构。
        # ------------------------------------------------------------
        for concept in self._get_all_concepts():
            concept.visit_count = 0
    
            for link in getattr(concept, 'task_links', ()):
                link.visit_count = 0
            
        
    def _restore_goal_snapshot(self, goal_term):
        snapshot = self.settled_best_by_goal.get(goal_term)
    
        if snapshot is None:
            self._reset_goal_runtime_state()
            return False
    
        # 恢复该目标的最佳链和推理记录
        self.inference_records = list(snapshot['inference_records'])
        self.best_chain = list(snapshot['best_chain'])
        self.best_chain_links = list(snapshot['best_chain_links'])
    
        self.best_achieving_level = snapshot['best_achieving_level']
        self.best_chain_length = snapshot['best_chain_length']
        self.current_achieving_level = snapshot['current_achieving_level']
    
        self.achieving_improvement_records = list(
            snapshot['achieving_improvement_records']
        )
    
        # 恢复 N/Q 统计
        self.edge_stats = {
            lid: dict(stat)
            for lid, stat in snapshot['edge_stats'].items()
        }
    
        self.parent_stats = dict(snapshot['parent_stats'])
    
        # 恢复 event ID，避免 record_id 冲突
        self.inference_event_counter = snapshot['inference_event_counter']
    
        # 当前 setup 的预算重新开始
        self.setup_success_count = 0
    
        self.batch_size = None
        self.batch_progress = 0
        self.no_improvement_batches = 0
        self.success_since_improvement = 0
    
        self.setup_settled = False
        self.search_finished = False
        self.stop_reason = None
    
        # 先清除 Memory 中所有对象的原生 visit_count
        for concept in self._get_all_concepts():
            concept.visit_count = 0
    
            for link in getattr(concept, 'task_links', ()):
                link.visit_count = 0
    
        # 恢复最佳链上边的原生 visit_count
        for link, count in snapshot['link_visit_counts'].values():
            link.visit_count = count
    
        # 恢复最佳链上父节点的原生 visit_count
        for concept, count in snapshot['node_visit_counts'].values():
            concept.visit_count = count
    
        return True

    # ================================================================
    # 选正宫：严酷宫禁，只选被目标册封的
    # ================================================================
    def _select_root_concept_by_naming(self):
        virgins = []
        wives = []

        for concept in list(self.memory.concepts):
            if getattr(concept, 'is_named', False):
                if getattr(concept, 'is_virgin', False):
                    virgins.append(concept)
                else:
                    wives.append(concept)

        def calc_topo_score(c):
            total = 0.0
            for link in c.task_links:
                task = link.target
                if task is not None and task.truth is not None:
                    total += task.truth.e
            return total


        if virgins:
            if len(virgins) > 1:
                virgins.sort(key=calc_topo_score, reverse=True)
            selected = virgins[0]
            print(f"  >>> 选根：翻牌子选到【处女】: {selected.term}")
            return selected

        if not wives:
            return None

        wives.sort(key=calc_topo_score, reverse=True)
        selected = wives[0]
        print(f"  >>> 选根：无处女，正宫竞争，选到: {selected.term}")
        return selected

    # ================================================================
    # 纯净 UCB 选边：从 belief_table 里找真正相连的边
    # ================================================================
    def _select_belief_by_ucb(self, concept, edge_stats, parent_visits,
                              skip_terms=None, premise1_link=None):
        if skip_terms is None:
            skip_terms = set()

        candidates = []

        for link in concept.task_links:
            task = link.target

            if not task.is_judgement or not task.term.is_statement:
                continue

            if skip_terms and task.term in skip_terms:
                continue

            if premise1_link is not None:
                if not premise1_link.novel(
                    link, Global.time, record_immediately=False
                ):
                    continue

            if task.term.subject == concept.term:
                other_term = task.term.predicate
            elif task.term.predicate == concept.term:
                other_term = task.term.subject
            else:
                continue

            target = self.memory.take_by_key(other_term, remove=False)

            if target is None:
                continue

            # --------------------------------------------------------
            # 时序前置过滤：
            # 第一前提必须至少存在一个时序兼容的第二前提。
            # 不满足的第一前提不能进入 UCB 候选集。
            # --------------------------------------------------------
            p1_key = id(link)

            mid_cache = getattr(self, '_mid_cache', None)

            if mid_cache is not None:
                second_candidates = mid_cache.get(p1_key)

                if second_candidates is None:
                    second_candidates = self._build_candidates_for_mid(
                        target, link
                    )
                    mid_cache[p1_key] = second_candidates
            else:
                second_candidates = self._build_candidates_for_mid(
                    target, link
                )

            if not second_candidates:
                continue

            candidates.append((link, target, task))

        return self._select_from_candidates(
            candidates, concept, edge_stats, parent_visits
        )
    
    def _build_candidates_for_mid(self, mid_concept, p1_link):
        """内层首次探索 B 时，遍历 B.task_links 构建候选集。
        前置 novel 只检查不记录（record_immediately=False）。
        """
        candidates = []
        for link in mid_concept.task_links:
            task = link.target
            if not task.is_judgement or not task.term.is_statement:
                continue
            if task.term.subject == mid_concept.term:
                other_term = task.term.predicate
            elif task.term.predicate == mid_concept.term:
                other_term = task.term.subject
            else:
                continue
            if not p1_link.novel(link, Global.time, record_immediately=False):
                continue
            target = self.memory.take_by_key(other_term, remove=False)
            if target is None:
                continue
            candidates.append((link, target, task))
        return candidates
        
    def _select_from_candidates(self, candidates, concept, edge_stats, parent_visits):
        """从候选集跑 UCB 选 top1，返回 (link, target, task) 或 None。"""
        if not candidates:
            return None
    
        def get_tie_break_score(c):
            task = c[2]
            if task.term.predicate == concept.term:
                return concept.in_degree
            elif task.term.subject == concept.term:
                return concept.out_degree
            return 0
    
        # 原逻辑：未探索边优先
        unexplored = [
            c for c in candidates
            if edge_stats.get(id(c[0]), {}).get('n', 0) == 0
        ]
    
        if unexplored:
            unexplored.sort(key=get_tie_break_score, reverse=True)
            return unexplored[0]
    
        # 原 UCB 探索项保留
        N_parent = parent_visits.get(id(concept), 0) + 1
        log_N = math.log(N_parent)
    
        scored = []
    
        for link, target, task in candidates:
            stat = edge_stats.get(
                id(link),
                {'n': 0, 'q': 0.0}
            )
    
            n = stat['n']
            Q = stat['q'] if n > 0 else 0.0
    
            ucb = Q + self.C_exploration * math.sqrt(log_N / n)
    
            scored.append((link, target, task, ucb))
    
        scored.sort(key=lambda x: x[3], reverse=True)
    
        # 原 epsilon_tie 破平规则保留
        if (
            len(scored) >= 2
            and abs(scored[0][3] - scored[1][3]) < self.epsilon_tie
        ):
            top_k = [
                s for s in scored
                if abs(s[3] - scored[0][3]) < self.epsilon_tie
            ]
    
            top_k.sort(key=get_tie_break_score, reverse=True)
            return top_k[0][:3]
    
        return scored[0][:3]


    def _cache_remove(self, p1_key, link):
        """从缓存列表移除指定 link 的候选（按 id 过滤）。"""
        if p1_key in self._mid_cache:
            self._mid_cache[p1_key] = [
                c for c in self._mid_cache[p1_key] if c[0] is not link
            ]
            
    def _extract_goal_chain(self, goal_term, visited=None):
        """递归回溯目标依赖；候选链按实际 G 优先、链长短优先。"""
        if visited is None:
            visited = set()
        if goal_term in visited:
            return []

        current_visited = set(visited)
        current_visited.add(goal_term)
        producers = [r for r in self.inference_records
                     if r['conclusion_term'] == goal_term]
        if not producers:
            return []

        best_chain = []
        best_key = (float('-inf'), float('-inf'))
        for record in producers:
            chain1 = self._extract_goal_chain(record['premise1_term'], current_visited)
            chain2 = self._extract_goal_chain(record['premise2_term'], current_visited)
            candidate = []
            seen_records = set()
            for item in chain1 + chain2 + [record]:
                rid = item.get('record_id', id(item))
                if rid not in seen_records:
                    seen_records.add(rid)
                    candidate.append(item)

            link_ids = set()
            for item in candidate:
                link_ids.add(id(item['premise1_link']))
                link_ids.add(id(item['premise2_link']))
            length = len(link_ids)
            # terminal producer 的 goal_level 是该条依赖链实际关联的 G。
            level = float(record.get('goal_level', 0.0) or 0.0)
            key = (level, -length)
            if key > best_key:
                best_key = key
                best_chain = candidate
        return best_chain

    def _update_best_chain(self, goal_term, achieving_level):
        """按 (G, -L) 词典序更新唯一最佳主链；相同则保留旧链。"""
        candidate_chain = self._extract_goal_chain(goal_term)
        if not candidate_chain:
            return False

        candidate_links = []
        seen = set()
        for record in candidate_chain:
            for link in (record['premise1_link'], record['premise2_link']):
                lid = id(link)
                if lid not in seen:
                    seen.add(lid)
                    candidate_links.append(link)

        candidate_length = len(candidate_links)
        # 从实际产生目标结论的记录取 G，不把当前全局 G 强行赋给任意短链。
        terminal_levels = [float(r.get('goal_level', 0.0) or 0.0)
                           for r in candidate_chain
                           if r['conclusion_term'] == goal_term]
        candidate_level = max(terminal_levels) if terminal_levels else float(achieving_level)

        replace = (
            candidate_level > self.best_achieving_level
            or (candidate_level == self.best_achieving_level
                and (self.best_chain_length == 0
                     or candidate_length < self.best_chain_length))
        )
        if not replace:
            return False

        self.best_chain = list(candidate_chain)
        self.best_chain_links = list(candidate_links)
        self.best_achieving_level = candidate_level
        self.best_chain_length = candidate_length
        return True

    def _settle_setup(self):
        """setup 清算：只保留唯一最佳主链，并按目标保存清算快照。"""
        if self.setup_settled:
            return
    
        # 1. 只保留最佳链上的有序推理记录
        keep_record_ids = {
            r.get('record_id', id(r))
            for r in self.best_chain
        }
    
        self.inference_records = [
            r for r in self.inference_records
            if r.get('record_id', id(r)) in keep_record_ids
        ]
    
        # 2. 只保留最佳链上的边统计
        keep_link_ids = {
            id(link)
            for link in self.best_chain_links
        }
    
        self.edge_stats = {
            lid: stat
            for lid, stat in self.edge_stats.items()
            if lid in keep_link_ids
        }
    
        # 3. 只保留最佳链上实际参与的父节点 N
        keep_parent_ids = set()
    
        for r in self.best_chain:
            for key in ('premise1_parent_id', 'premise2_parent_id'):
                if r.get(key) is not None:
                    keep_parent_ids.add(r[key])
    
        self.parent_stats = {
            pid: n
            for pid, n in self.parent_stats.items()
            if pid in keep_parent_ids
        }
    
        # 4. 链外原生访问次数清零
        for concept in self._get_all_concepts():
            if id(concept) not in keep_parent_ids:
                concept.visit_count = 0
    
            for link in getattr(concept, 'task_links', ()):
                if id(link) not in keep_link_ids:
                    link.visit_count = 0
    
        # 5. 保存最佳链上节点的对象引用及原生 N
        node_visit_counts = {}
    
        for concept in self._get_all_concepts():
            if id(concept) in keep_parent_ids:
                node_visit_counts[id(concept)] = (
                    concept,
                    concept.visit_count
                )
    
        # 6. 保存最佳链上边的对象引用及原生 N
        link_visit_counts = {}
    
        for concept in self._get_all_concepts():
            for link in getattr(concept, 'task_links', ()):
                if id(link) in keep_link_ids:
                    link_visit_counts[id(link)] = (
                        link,
                        link.visit_count
                    )
    
        # 7. 按目标保存清算快照
        #    保留对象引用，确保 id(link)、id(concept) 对应关系不变。
        if self.current_goal_term is not None:
            self.settled_best_by_goal[self.current_goal_term] = {
                'inference_records': list(self.inference_records),
    
                'best_chain': list(self.best_chain),
                'best_chain_links': list(self.best_chain_links),
    
                'best_achieving_level': self.best_achieving_level,
                'best_chain_length': self.best_chain_length,
                'current_achieving_level': self.current_achieving_level,
    
                'achieving_improvement_records': list(
                    self.achieving_improvement_records
                ),
    
                'edge_stats': {
                    lid: dict(stat)
                    for lid, stat in self.edge_stats.items()
                },
    
                'parent_stats': dict(self.parent_stats),
    
                'inference_event_counter': self.inference_event_counter,
    
                'node_visit_counts': node_visit_counts,
                'link_visit_counts': link_visit_counts,
            }
    
        self.setup_settled = True
        
    def _finalize_setup(self, goal_term=None, achieving_level=None):
        """统一结束 setup：更新最佳链 Q，再按唯一最佳链清算。"""
        if self.setup_settled:
            return
        
        if goal_term is not None and achieving_level is not None:
            self._update_best_chain(goal_term, achieving_level)
    
        # Q 是历史最高值，只升不降。
        # 只更新最佳链上的边。
        for link in self.best_chain_links:
            stat = self.edge_stats.setdefault(
                id(link),
                {'n': 0, 'q': 0.0}
            )
    
            stat['q'] = max(
                stat['q'],
                self.best_achieving_level
            )
    
        self._settle_setup()

    # ================================================================
    # 核心主循环：死磕正宫，三锁防毒，铁血废后
    # ================================================================
    def step(self):
        self.step_count += 1
        tasks_derived = []
        V = self._VERBOSE
    
        if V:
            print("\n" + "=" * 80)
            print(f"STEP {self.step_count} 开始 (死磕到底，绝不废后)")
            print("=" * 80)
    
        # ------------------------------------------------------------
        # 1. 选择目标
        # ------------------------------------------------------------
        goal = self._select_goal()
    
        if goal is None:
            self.search_finished = True
            self.stop_reason = "no_goal"
            self._finalize_setup()
            return tasks_derived
    
        goal_term = goal.term
    
        # ------------------------------------------------------------
        # 2. 目标切换
        #    先清算旧目标，再恢复新目标自己的历史快照。
        #    不删除 Memory 中的知识、拓扑和真值。
        # ------------------------------------------------------------
        if self.current_goal_term != goal_term:
    
            # 先清算离开的旧目标，不能先清空旧统计。
            if self.current_goal_term is not None:
                self._finalize_setup(
                    self.current_goal_term,
                    self.current_achieving_level
                )
    
            self.current_goal_term = goal_term
    
            # 恢复该目标自己的最佳链快照；
            # 如果是第一次遇到该目标，则初始化独立状态。
            self._restore_goal_snapshot(goal_term)
    
        # 目标已经停止搜索，则不再重复运行
        if self.search_finished:
            return tasks_derived
    
        # ------------------------------------------------------------
        # 3. 原有目标实现程度检查
        # ------------------------------------------------------------
        a = self._get_achieving_level(goal)
    
        if a >= self.ACHIEVE_THRESHOLD:
            self._propagate_achievement(goal.term, a)
    
        if a >= 0.95:
            self.search_finished = True
            self.stop_reason = "goal_achieved"
    
            if V:
                print(f"★ 目标已达成 (实现程度 {a:.3f})")
    
            # 提前返回之前也必须清算
            self._finalize_setup(goal_term, a)
    
            return tasks_derived
    
        if not goal_term.is_statement:
            self.search_finished = True
            self.stop_reason = "invalid_goal"
            self._finalize_setup(goal_term, a)
            return tasks_derived
    
        # ------------------------------------------------------------
        # 4. 原有目标刷新和概念册封逻辑
        # ------------------------------------------------------------
        if self.last_goal_term != goal_term:
    
            if V:
                print("  >>> 目标刷新！触发【小别胜新婚】")
    
            for term in goal_term.sub_terms:
    
                if term.is_statement:
                    continue
    
                is_pure_property = (
                    term.is_compound
                    and getattr(term, 'connector', None) == Connector.IntensionalSet
                )
    
                if not is_pure_property:
                    g_concept = self.memory.take_by_key(
                        term,
                        remove=False
                    )
    
                    if g_concept:
                        g_concept.is_named = True
                        g_concept.is_virgin = True
    
                        if V:
                            print(f"      - 【正宫】入宫: {term}")
    
            self.last_goal_term = goal_term
    
        # ------------------------------------------------------------
        # 5. 原有根节点选择
        # ------------------------------------------------------------
        root_concept = self._select_root_concept_by_naming()
    
        if root_concept is None:
            self.search_finished = True
            self.stop_reason = "no_root_concept"
            self._finalize_setup(goal_term, a)
            return tasks_derived
    
        if getattr(root_concept, 'is_virgin', False):
            root_concept.is_virgin = False
    
        if V:
            print(f"2. 选中正宫: {root_concept.term}")
    
        # ------------------------------------------------------------
        # 6. 搜索状态
        # ------------------------------------------------------------
        dead_mids = set()
    
        # 改为跨 step 持久化统计
        edge_stats = self.edge_stats
    
        # 父节点 N 跨 step 持久化，且只在成功 inference event 后增加。
        parent_visits = self.parent_stats
    
        # 原 path 统计保留
        path = []
    
        # 原缓存机制保留
        self._mid_cache = {}
    
        # 原主链 / 干扰统计保留
        main_chain_terms = getattr(
            self,
            '_main_chain_terms',
            set()
        )
    
        interference_atoms = getattr(
            self,
            '_interference_atoms',
            set()
        )
    
        main_hits = 0
        main_total = 0
        visited_interference = set()
    
        # 当前 step 成功推理次数
        success_count = 0
    
        # ------------------------------------------------------------
        # 7. 主搜索循环
        #    300 次成功推理是整个目标 setup 的累计上限
        # ------------------------------------------------------------
        while (
            self.setup_success_count < self.MAX_ROLLOUT_DEPTH
            and success_count < self.MAX_ROLLOUT_DEPTH
            and not self.search_finished
        ):
    
            # --------------------------------------------------------
            # 7.1 选择第一条边
            # --------------------------------------------------------
            chosen1 = self._select_belief_by_ucb(
                root_concept,
                edge_stats,
                parent_visits,
                skip_terms=dead_mids
            )
    
            if not chosen1:
                if V:
                    print(
                        f"  正宫 {root_concept.term} "
                        "所有可用通房耗尽，本轮结束。"
                    )
    
                self.search_finished = True
                self.stop_reason = "paths_exhausted"
                break
    
            premise1 = chosen1[2]
    
            if premise1.term.subject == root_concept.term:
                mid_term = premise1.term.predicate
    
            elif premise1.term.predicate == root_concept.term:
                mid_term = premise1.term.subject
    
            else:
                dead_mids.add(premise1.term)
                continue
    
            if V:
                print(
                    f"  正宫挑中通房: {premise1.term} "
                    f"(中项: {mid_term})"
                )
    
            mid_concept = self.memory.take_by_key(
                mid_term,
                remove=False
            )
    
            if mid_concept is None:
                dead_mids.add(premise1.term)
                continue
    
            got_success_this_round = False
            p1_key = id(chosen1[0])
    
            # --------------------------------------------------------
            # 7.2 内层候选循环
            #     原 _mid_cache 机制保留
            # --------------------------------------------------------
            while True:
    
                if p1_key not in self._mid_cache:
                    candidates = self._build_candidates_for_mid(
                        mid_concept,
                        chosen1[0]
                    )
    
                    self._mid_cache[p1_key] = candidates
    
                cached = self._mid_cache[p1_key]
    
                if not cached:
                    if V:
                        print(
                            f"  通房 {mid_term} 耗尽，"
                            "彻底抛弃，换下一个通房。"
                        )
    
                    dead_mids.add(premise1.term)
                    break
    
                chosen2 = self._select_from_candidates(
                    cached,
                    mid_concept,
                    edge_stats,
                    parent_visits
                )
    
                if chosen2 is None:
                    if V:
                        print(
                            f"  通房 {mid_term} 耗尽，"
                            "彻底抛弃，换下一个通房。"
                        )
    
                    dead_mids.add(premise1.term)
                    break
    
                premise2 = chosen2[2]
    
                # ----------------------------------------------------
                # 原有前提过滤：保持不变
                # ----------------------------------------------------
                if (
                    premise2.term.subject != mid_concept.term
                    and premise2.term.predicate != mid_concept.term
                ):
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                if (
                    premise2.term == premise1.term
                    or (
                        premise2.term.subject == premise1.term.predicate
                        and premise2.term.predicate == premise1.term.subject
                    )
                ):
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                if not chosen1[0].novel(
                    chosen2[0],
                    Global.time
                ):
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                if premise1.evidential_base.is_overlaped(
                    premise2.evidential_base
                ):
                    if V:
                        print("    [锁二] 证据重叠，防乱伦。")
    
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                # NARS Link / 父节点访问统计延后到成功分支，失败不计数。
    
                # ----------------------------------------------------
                # 7.3 执行 NARS 推理
                # ----------------------------------------------------
                try:
                    res, cached_res = self.reasoner.inference.inference(
                        premise1.sentence,
                        premise2.sentence
                    )
    
                except Exception:
                    # 失败推理不增加 edge_stats['n']
                    # 不增加 setup_success_count
                    # 不推进 Global.time
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                # ----------------------------------------------------
                # 7.4 过滤推理结果
                #     原有规则保持不变
                # ----------------------------------------------------
                valid_results = []
    
                for item in res:
                    try:
                        (term, rule_name), truth = item
                    except Exception:
                        continue
    
                    if (
                        not term.is_statement
                        or term.copula != Copula.Inheritance
                    ):
                        continue
    
                    if (
                        not term.subject.is_atom
                        or not term.predicate.is_atom
                    ):
                        continue
    
                    if (
                        term == premise1.term
                        or term == premise2.term
                    ):
                        continue
    
                    if (
                        term.subject == premise1.term.predicate
                        and term.predicate == premise2.term.subject
                    ):
                        continue
    
                    existing = self.memory.take_by_key(
                        term,
                        remove=False
                    )
    
                    if (
                        existing
                        and existing.belief_table
                        and existing.belief_table.first()
                    ):
                        continue
    
                    valid_results.append((term, truth))
    
                # ----------------------------------------------------
                # 7.5 成功推理分支
                # ----------------------------------------------------
                if valid_results:
    
                    if V:
                        print(
                            f"    ★ 临幸成功！生皇子: "
                            f"{valid_results[0][0]}"
                        )
    
                    # 原主链 / 干扰统计
                    main_total += 1
    
                    try:
                        if (
                            premise1.term in main_chain_terms
                            and premise2.term in main_chain_terms
                        ):
                            main_hits += 1
    
                        for t in (
                            premise1.term.subject,
                            premise1.term.predicate,
                            premise2.term.subject,
                            premise2.term.predicate
                        ):
                            if t in interference_atoms:
                                visited_interference.add(t)
    
                    except Exception:
                        pass
    
                    # 一次成功 inference event 的全部结果共享 event_id 和时间戳。
                    inference_timestamp = Global.time
                    self.inference_event_counter += 1
                    inference_event_id = self.inference_event_counter
    
                    # Stamp_merge 合并两条前提的 evidence base；
                    # Global.time 不进入证据集。
                    try:
                        merged_stamp = Stamp_merge(
                            premise1.stamp, premise2.stamp, None
                        )
                    except TypeError:
                        merged_stamp = Stamp_merge(
                            premise1.stamp, premise2.stamp
                        )
    
                    # 每个成功 inference event 只比较一次 G。
                    # old_G 是接受本 event 的全部结果之前的当前实现程度。
                    old_ach_level = self._get_achieving_level(goal)
    
                    # 先接受本 event 的全部结果，再读取一次最终 G；
                    # 同一 event 的多个结果共享同一个 new_G、event_id 和时间戳。
                    derived_items = []
    
                    for term, truth in valid_results:
                        new_task = Task(
                            Judgement(term, merged_stamp, truth),
                            premise1.budget
                        )
                        self.memory.accept(new_task)
                        tasks_derived.append(new_task)
                        derived_items.append((term, truth))
    
                    new_ach_level = self._get_achieving_level(goal)
                    ach_level = new_ach_level
    
                    if ach_level >= self.ACHIEVE_THRESHOLD:
                        if V:
                            print(f"  ★ 发现最终目标已达成！{goal.term}")
    
                        self._propagate_achievement(goal.term, ach_level)
    
                    for term, truth in derived_items:
                        self.inference_records.append({
                            'record_id': (inference_event_id, str(term)),
                            'inference_event_id': inference_event_id,
                            'premise1_term': premise1.term,
                            'premise2_term': premise2.term,
                            'conclusion_term': term,
                            'premise1_link': chosen1[0],
                            'premise2_link': chosen2[0],
                            'premise1_parent_id': id(root_concept),
                            'premise2_parent_id': id(mid_concept),
                            'truth': truth,
                            'timestamp': inference_timestamp,
                            'goal_level': ach_level,
                        })
                    
                    # 仅成功推理事件推进一次全局时间
                    Global.time += 1
                    # 一次成功 inference event 只记录一组路径
                    path.append((
                        chosen1[0],
                        chosen2[0]
                    ))
    
                    # ------------------------------------------------
                    # 成功后才增加 UCB N
                    # 每次成功推理，两条参与边各增加一次
                    # ------------------------------------------------
                    edge_stats.setdefault(
                        id(chosen1[0]),
                        {'n': 0, 'q': 0.0}
                    )['n'] += 1
    
                    edge_stats.setdefault(
                        id(chosen2[0]),
                        {'n': 0, 'q': 0.0}
                    )['n'] += 1
    
                    # 一次成功 event：两条参与边所属的两个父节点各 +1。
                    parent_visits[id(root_concept)] = (
                        parent_visits.get(id(root_concept), 0) + 1
                    )
                    parent_visits[id(mid_concept)] = (
                        parent_visits.get(id(mid_concept), 0) + 1
                    )
    
                    # Link / Concept 原生访问计数也只在成功 event 后增加。
                    chosen1[0].visit_count += 1
                    chosen2[0].visit_count += 1
                    root_concept.visit_count += 1
                    mid_concept.visit_count += 1
    
                    # ------------------------------------------------
                    # 更新成功推理计数
                    # ------------------------------------------------
                    success_count += 1
                    self.setup_success_count += 1
    
                    # 一次 inference event 只推进一次时间
                    Global.time += 1
    
                    # ------------------------------------------------
                    # 7.6 逐次记录 achieving level：只记录增长，不记录下降
                    #     当前 G 允许下降；历史最高 G 不下降。
                    # ------------------------------------------------
                    if new_ach_level > old_ach_level:
                        self.achieving_improvement_records.append({
                            'inference_event_id': inference_event_id,
                            'timestamp': inference_timestamp,
                            'success_index': self.setup_success_count,
                            'previous_achieving_level': old_ach_level,
                            'achieving_level': new_ach_level,
                            'delta': new_ach_level - old_ach_level,
                        })
    
                        # k 是从上一次 G 增长（或 setup 起点）到本次增长，
                        # 所消耗的成功 inference event 数，包含本次 event。
                        self.success_since_improvement += 1
                        self.batch_size = max(self.success_since_improvement, 1)
                        self.success_since_improvement = 0
                        self.batch_progress = 0
                        self.no_improvement_batches = 0
    
                    else:
                        # 持平和下降都属于无提升；下降不写入增长记录。
                        self.success_since_improvement += 1
    
                        if self.batch_size is not None:
                            self.batch_progress += 1
    
                            if self.batch_progress >= self.batch_size:
                                self.no_improvement_batches += 1
                                self.batch_progress = 0
    
                                if V:
                                    print(
                                        "  [停止监测] "
                                        f"连续无提升批次："
                                        f"{self.no_improvement_batches}/2"
                                    )
    
                                if self.no_improvement_batches >= 2:
                                    self.search_finished = True
                                    self.stop_reason = (
                                        "two_batches_without_improvement"
                                    )
    
                                    if V:
                                        print(
                                            "  [停止] 连续两个 k 批次"
                                            "没有 achieving level 提升。"
                                        )
    
                    # 每次成功 event 都刷新当前 G（允许下降）。
                    self.current_achieving_level = new_ach_level
    
                    # 历史最高 G 只增不减，用于最佳链与 Q 反馈。
                    if new_ach_level > self.best_achieving_level:
                        self._update_best_chain(goal_term, new_ach_level)
    
                        if new_ach_level > self.best_achieving_level:
                            self.best_achieving_level = new_ach_level
    
                    # ------------------------------------------------
                    # 7.7 达到目标则停止
                    # ------------------------------------------------
                    if new_ach_level >= 0.95:
    
                        self.search_finished = True
                        self.stop_reason = "goal_achieved"
    
                        if V:
                            print(
                                f"★ 目标完成，achieving level="
                                f"{new_ach_level:.4f}"
                            )
    
                    self._cache_remove(
                        p1_key,
                        chosen2[0]
                    )
    
                    got_success_this_round = True
                    break
    
                # ----------------------------------------------------
                # 没有有效结果：失败，不计入成功推理预算
                # ----------------------------------------------------
                self._cache_remove(
                    p1_key,
                    chosen2[0]
                )
    
            # 内层循环结束，继续外层搜索
            if self.search_finished:
                break
    
            if not got_success_this_round:
                continue
    
        # ------------------------------------------------------------
        # 8. step 结束时检查当前目标实现程度
        # ------------------------------------------------------------
        G = self._get_achieving_level(goal)
    
        if G >= self.ACHIEVE_THRESHOLD:
            self._propagate_achievement(
                goal.term,
                G
            )
    
        # 更新最佳主链
        self._update_best_chain(
            goal_term,
            G
        )
    
        # ------------------------------------------------------------
        # 9. 只对跨 step 保存的最佳主链更新 Q
        #    Q(e) = max(Q(e), G)
        #    不再对本 step 探索过的所有边统一奖励
        # ------------------------------------------------------------
        for link in self.best_chain_links:
    
            stat = edge_stats.setdefault(
                id(link),
                {'n': 0, 'q': 0.0}
            )
    
            if self.best_achieving_level > stat['q']:
                stat['q'] = self.best_achieving_level
    
        # ------------------------------------------------------------
        # 10. 检查停止条件
        # ------------------------------------------------------------
    
        if G >= 0.95:
            self.search_finished = True
            self.stop_reason = "goal_achieved"
    
        elif (
            self.setup_success_count >= self.MAX_ROLLOUT_DEPTH
            and not self.search_finished
        ):
            self.search_finished = True
            self.stop_reason = "success_budget_exhausted"
    
        # 只要整个 setup 停止，不论停止原因，都执行一次清算。
        if self.search_finished:
            self._finalize_setup(goal_term, G)
    
        # ------------------------------------------------------------
        # 11. 原 last_path_info 统计完整保留
        # ------------------------------------------------------------
        all_truths = []
        path_ids = set()
    
        for p1_link, p2_link in path:
    
            path_ids.add(id(p1_link))
            path_ids.add(id(p2_link))
    
            for link in (p1_link, p2_link):
    
                if (
                    link.target is not None
                    and link.target.truth is not None
                ):
                    all_truths.append(link.target.truth.e)
    
        self.last_path_info = {
            'path_length': len(path),
    
            'path_avg_truth': (
                sum(all_truths) / len(all_truths)
                if all_truths else None
            ),
    
            'path_min_truth': (
                min(all_truths)
                if all_truths else None
            ),
    
            'path_edge_ids': path_ids,
    
            'success_count': success_count,
    
            'main_chain_hit_rate': (
                main_hits / main_total
                if main_total > 0 else None
            ),
    
            'n_interference_visited': len(visited_interference),
    
            # 新增状态信息
            'setup_success_count': self.setup_success_count,
            'best_achieving_level': self.best_achieving_level,
            'current_achieving_level': self.current_achieving_level,
            'achieving_improvement_records': list(
                self.achieving_improvement_records
            ),
            'best_chain_length': self.best_chain_length,
            'no_improvement_batches': self.no_improvement_batches,
            'search_finished': self.search_finished,
            'stop_reason': self.stop_reason,
        }
    
        return tasks_derived
    
    # ================================================================
    # 以下为配套辅助函数，原汁原味保留，确保不报错
    # ================================================================
    def _select_goal_by_ucb(self, root_concept):
        """老版保留，旧逻辑用，现在的死磕逻辑用不到，但留着防报错"""
        candidates = []
        for link in root_concept.task_links:
            task = link.target
            if not hasattr(task, 'is_goal') or not task.is_goal or not task.term.is_statement:
                continue
            if task.term.predicate != root_concept.term:
                continue
            candidates.append((link, task))

        if not candidates:
            return None

        unexplored = [c for c in candidates if c[0].visit_count == 0]
        if unexplored:
            unexplored.sort(key=lambda c: c[1].truth.e if c[1].truth else 0.0, reverse=True)
            chosen_link, chosen_task = unexplored[0]
            chosen_link.visit_count += 1
            return (chosen_link, chosen_task)

        N_parent = root_concept.visit_count + 1
        scored = []
        for link, task in candidates:
            Q_avg = link.total_reward / link.visit_count
            ucb = Q_avg + self.C_exploration * math.sqrt(math.log(N_parent) / link.visit_count)
            scored.append((link, task, ucb))
        scored.sort(key=lambda x: x[2], reverse=True)
        best_link, best_task, _ = scored[0]
        best_link.visit_count += 1
        return (best_link, best_task)

    def _propagate_achievement(self, goal_term, level):
        old = self.goal_achieving.get(goal_term, 0.0)
        if level <= old:
            return
        self.goal_achieving[goal_term] = level

        parent_info = self.goal_parent.get(goal_term)
        if parent_info is None:
            return
        parent_term, belief_truth = parent_info
        parent_level = min(level, belief_truth)
        self._propagate_achievement(parent_term, parent_level)

    def _select_goal(self):
        if not self.global_goals:
            return None
        sorted_goals = sorted(self.global_goals, key=lambda g: g.truth.e, reverse=True)
        top4 = sorted_goals[:4]
        deltas = [(g, g.truth.e - self._get_achieving_level(g)) for g in top4]
        if not deltas:
            return None
        return max(deltas, key=lambda x: x[1])[0]

    def _get_achieving_level(self, goal):
        concept = self.memory.take_by_key(goal.term, remove=False)
        if concept is None:
            return 0.0
        belief = concept.match_belief(goal.sentence)
        if belief is not None:
            return belief.truth.e
        return 0.0

    def _get_or_create_context(self, goal):
        gid = id(goal)
        if gid not in self.contexts:
            self.context_counter += 1
            ctx = GoalContext(goal, self.context_counter)
            self.contexts[gid] = ctx
        return self.contexts[gid]

    def _print_candidate_links(self, concept):
        N_parent = concept.visit_count + 1

        def _emit(link, kind):
            N_edge = link.visit_count
            target = link.target
            deg_out = getattr(target, 'out_degree', 0)
            deg_in = getattr(target, 'in_degree', 0)
            if N_edge == 0:
                q_avg = 0.0
                ucb_str = "∞"
            else:
                q_avg = link.total_reward / N_edge
                ucb = q_avg + self.C_exploration * math.sqrt(
                    math.log(N_parent) / N_edge
                )
                ucb_str = f"{ucb:.3f}"
            term_str = str(target.term)[:40]
            print(f"   [{kind}] {term_str:<40} | 边N={N_edge:>2} | "
                  f"Q={q_avg:.3f} | 出={deg_out} 入={deg_in} | UCB={ucb_str}")

        task_links = list(concept.task_links)
        term_links = list(concept.term_links)
        if task_links:
            print("   ── task_links ──")
            for link in task_links:
                _emit(link, 'T')
        if term_links:
            print("   ── term_links ──")
            for link in term_links:
                _emit(link, 'L')

    def _get_all_concepts(self):
        if isinstance(self.memory.concepts, dict):
            return list(self.memory.concepts.values())
        else:
            return list(self.memory.concepts)
