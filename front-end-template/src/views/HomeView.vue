<template>
  <div>
    <HomeHeader v-if="!isEvaluationPage" />
    <router-view />
    <HomeFooter v-if="!isEvaluationPage" />
  </div>
</template>

<script>
import HomeHeader from "@/components/HomeHeader.vue";
import HomeFooter from "@/components/HomeFooter.vue";

export default {
  name: "HomeView",
  components: {
    HomeHeader,
    HomeFooter
  },
  computed: {
    isEvaluationPage() {
      return ['home', 'quality-eval'].includes(this.$route.name)
    }
  }
};
</script>
